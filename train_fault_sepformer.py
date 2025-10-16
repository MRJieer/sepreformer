# train_fault_sepformer.py
import os, json, argparse, warnings, random, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import h5py, yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# 性能加速开关
torch.backends.cudnn.benchmark = True
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# 使用 SepReformer 的三段主干作为特征提取器
from models.SepReformer_Base_WSJ0.modules.module import AudioEncoder, FeatureProjector, Separator


# ======================= 数据集 =======================
class AlignedH5Dataset(Dataset):
    """
    从 aligned CSV/H5 中按 segment_id 读取 1D 时域片段，并返回 (waveform, label_id)
    支持 cache_signals: 将 HDF5 中的所有段一次性读到内存，加速训练（建议开启）。
    """
    def __init__(self, csv_path, h5_path, label2id, is_train=True, cache_signals=False):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.h5_path = h5_path
        self.is_train = is_train
        self.label2id = label2id
        self.cache_signals = cache_signals

        for col in ['segment_id', 'label']:
            assert col in self.df.columns, f"CSV 缺少列: {col}"

        self.seg_ids = self.df['segment_id'].values
        self.labels = self.df['label'].map(self.label2id).astype(int).values

        self._signals = None
        if self.cache_signals:
            t0 = time.time()
            self._signals = {}
            with h5py.File(h5_path, 'r') as h5:
                for seg in self.seg_ids:
                    self._signals[seg] = h5[seg][:].astype(np.float32)
            print(f"[DATA] cached {len(self.seg_ids)} segments into RAM in {time.time()-t0:.1f}s")
        else:
            self.h5 = h5py.File(h5_path, 'r')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        seg_id = self.seg_ids[idx]
        if self._signals is not None:
            x = self._signals[seg_id]
        else:
            x = self.h5[seg_id][:]
        x = x.astype(np.float32)

        # 每段标准化
        std = np.std(x)
        if std > 1e-8:
            x = (x - np.mean(x)) / (std + 1e-6)

        # 轻微数据增强（仅训练）
        if self.is_train:
            x = x * (1.0 + (np.random.rand() - 0.5) * 0.1)  # 幅度扰动
            shift = np.random.randint(-16, 17)              # 环移
            x = np.roll(x, shift)

        y = self.labels[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

    def __del__(self):
        if hasattr(self, 'h5'):
            try: self.h5.close()
            except Exception: pass


# ======================= 模型 =======================
class FaultSepReformerClassifier(nn.Module):
    """
    使用 AudioEncoder → FeatureProjector → Separator 提取时序特征，
    然后全局池化 + 线性层做多类故障分类。
    兼容分离器把 num_spks 展开到 batch 的情形。
    """
    def __init__(self, module_audio_enc: dict, module_feature_projector: dict,
                 module_separator: dict, num_classes: int, num_spks: int = 2):
        super().__init__()
        self.audio_encoder = AudioEncoder(**module_audio_enc)
        self.feature_projector = FeatureProjector(**module_feature_projector)
        self.separator = Separator(**module_separator)
        self.num_spks = num_spks

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),   # [B, C, T] -> [B, C, 1]
            nn.Flatten(1),             # [B, C]
            nn.LazyLinear(num_classes) # 首次前向时自动确定 in_features
        )

    def forward(self, x_wave):             # 期望 [B, T] 或 [B,1,T]
        # 避免出现 [B,1,1,T]：若已有通道维，先去掉
        if x_wave.dim() == 3 and x_wave.size(1) == 1:
            x_wave = x_wave.squeeze(1)     # -> [B, T]
        B = x_wave.size(0)

        enc = self.audio_encoder(x_wave)   # [B, C1, T1]（按仓库实现）
        feat = self.feature_projector(enc) # [B, C2, T2]
        sep_out = self.separator(feat)

        # 统一拿到一个特征张量 last_stage: [?, C, T]
        if isinstance(sep_out, (list, tuple)):
            last_stage = sep_out[0]
        else:
            last_stage = sep_out

        # 将“说话人/源”维折回 batch（若存在）
        # 情况 A: [B*num_spks, C, T]
        if last_stage.dim() == 3 and last_stage.size(0) == B * self.num_spks:
            C, T = last_stage.size(1), last_stage.size(2)
            last_stage = last_stage.view(B, self.num_spks, C, T).mean(dim=1)  # -> [B, C, T]
        # 情况 B: [B, num_spks, C, T]
        elif last_stage.dim() == 4 and last_stage.size(1) == self.num_spks:
            last_stage = last_stage.mean(dim=1)  # -> [B, C, T]
        # 情况 C: 已经是 [B, C, T]，不处理

        logits = self.classifier(last_stage)     # [B, num_classes]
        return logits


# ======================= 训练/验证（含 AMP 与 tqdm） =======================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None, amp=False):
    model.train()
    total_loss, preds, gts = 0.0, [], []
    pbar = tqdm(loader, desc="train", leave=False)
    for xb, yb in pbar:
        xb = xb.to(device, non_blocking=True)  # [B, T]
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if amp and scaler is not None:
            with torch.cuda.amp.autocast():
                out = model(xb)             # [B, num_classes]
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * yb.size(0)
        batch_pred = out.argmax(1).detach().cpu().numpy()
        batch_gt = yb.detach().cpu().numpy()
        preds.append(batch_pred)
        gts.append(batch_gt)
        pbar.set_postfix(loss=loss.item(), acc=(batch_pred == batch_gt).mean()*100)

    preds = np.concatenate(preds); gts = np.concatenate(gts)
    acc = accuracy_score(gts, preds)
    f1 = f1_score(gts, preds, average='macro')
    return total_loss / len(loader.dataset), acc, f1


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, preds, gts = 0.0, [], []
    pbar = tqdm(loader, desc="valid", leave=False)
    for xb, yb in pbar:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        out = model(xb)
        loss = criterion(out, yb)
        total_loss += loss.item() * yb.size(0)
        batch_pred = out.argmax(1).cpu().numpy()
        batch_gt = yb.cpu().numpy()
        preds.append(batch_pred)
        gts.append(batch_gt)
        pbar.set_postfix(loss=loss.item(), acc=(batch_pred == batch_gt).mean()*100)

    preds = np.concatenate(preds); gts = np.concatenate(gts)
    acc = accuracy_score(gts, preds)
    f1 = f1_score(gts, preds, average='macro')
    return total_loss / len(loader.dataset), acc, f1


# ======================= 主流程 =======================
def _dig_num_spks(d):
    """递归在嵌套 dict 中查找 num_spks；找不到返回 None"""
    if isinstance(d, dict):
        if 'num_spks' in d:
            return d['num_spks']
        for v in d.values():
            got = _dig_num_spks(v)
            if got is not None:
                return got
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str, default='./data')
    ap.add_argument('--csv', type=str, default='source_DE_aligned_features.csv')
    ap.add_argument('--h5', type=str, default='source_DE_aligned_signals.h5')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--num_workers', type=int, default=0)   # Windows + h5py 推荐 0
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--save_dir', type=str, default='./checkpoints/fault_sepformer')
    ap.add_argument('--cfg', type=str, default='./models/SepReformer_Base_WSJ0/configs.yaml')
    ap.add_argument('--amp', type=int, default=1, help='启用混合精度(仅GPU)，默认1')
    ap.add_argument('--cache_signals', type=int, default=1, help='将H5全部段缓存入内存，默认1')
    ap.add_argument('--patience', type=int, default=10, help='验证集早停耐心值')
    args = ap.parse_args()

    # 随机种子
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    csv_path = os.path.join(args.data_dir, args.csv)
    h5_path  = os.path.join(args.data_dir, args.h5)
    assert os.path.exists(csv_path), f"CSV not found: {csv_path}"
    assert os.path.exists(h5_path),  f"H5  not found: {h5_path}"

    # 读取 CSV 并拟合标签编码器
    df_all = pd.read_csv(csv_path)
    assert 'label' in df_all.columns and 'segment_id' in df_all.columns, "CSV 必须包含 label / segment_id 列"
    labels = df_all['label'].values
    le = LabelEncoder()
    y_all = le.fit_transform(labels)
    classes = le.classes_.tolist()
    num_classes = len(classes)
    np.save(os.path.join(args.save_dir, 'label_encoder.npy'), np.array(classes))
    label2id = {c: i for i, c in enumerate(classes)}
    print(f"[INFO] Classes: {classes}")

    # 按文件分组划分 train/val（避免同一源文件泄漏）
    def to_file_id(seg_id: str):
        parts = str(seg_id).split('_')
        return parts[1] if len(parts) >= 2 else seg_id

    df_all['file_id'] = df_all['segment_id'].apply(to_file_id)
    file_ids = df_all['file_id'].unique().tolist()
    random.Random(args.seed).shuffle(file_ids)

    n_val = max(1, int(0.2 * len(file_ids)))
    val_ids = set(file_ids[:n_val])
    train_mask = ~df_all['file_id'].isin(val_ids)
    val_mask   = ~train_mask

    df_train = df_all[train_mask].reset_index(drop=True)
    df_val   = df_all[val_mask].reset_index(drop=True)
    df_train.to_csv(os.path.join(args.save_dir, 'train_split.csv'), index=False)
    df_val.to_csv(os.path.join(args.save_dir, 'val_split.csv'), index=False)
    print(f"[INFO] Train size: {len(df_train)} | Val size: {len(df_val)} | Files val: {len(val_ids)}")

    # DataLoader
    train_ds = AlignedH5Dataset(os.path.join(args.save_dir, 'train_split.csv'),
                                h5_path, label2id, is_train=True,  cache_signals=bool(args.cache_signals))
    val_ds   = AlignedH5Dataset(os.path.join(args.save_dir, 'val_split.csv'),
                                h5_path, label2id, is_train=False, cache_signals=bool(args.cache_signals))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # 读取配置（只取三段模块的配置）
    with open(args.cfg, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    module_audio_enc = cfg.get('module_audio_enc', {})
    module_feature_projector = cfg.get('module_feature_projector', {})
    module_separator = cfg.get('module_separator', {})

    present = [k for k in ['module_audio_enc','module_feature_projector','module_separator'] if k in cfg]
    print("[INFO] Loaded config keys:", present)

    # 从 YAML（含嵌套）中获取 num_spks（找不到则默认 2）
    def _dig_num_spks(d):
        if isinstance(d, dict):
            if 'num_spks' in d: return d['num_spks']
            for v in d.values():
                got = _dig_num_spks(v)
                if got is not None: return got
        return None
    num_spks = _dig_num_spks(cfg) or 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")
    print(f"[INFO] num_spks = {num_spks}")

    # 构建模型
    model = FaultSepReformerClassifier(module_audio_enc, module_feature_projector, module_separator,
                                       num_classes, num_spks=num_spks).to(device)

    # 类别不均衡：balanced 权重
    class_weights = compute_class_weight('balanced', classes=np.unique(y_all), y=y_all)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # AMP
    use_amp = bool(args.amp and torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # 日志与早停
    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'logs'))
    best_acc, best_path = 0.0, os.path.join(args.save_dir, 'best_model.pth')
    log = {'train': [], 'val': []}
    patience, bad_epochs = args.patience, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp)
        va_loss, va_acc, va_f1 = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        # 写入 TensorBoard
        writer.add_scalar('loss/train', tr_loss, epoch)
        writer.add_scalar('loss/val',   va_loss, epoch)
        writer.add_scalar('acc/train',  tr_acc,  epoch)
        writer.add_scalar('acc/val',    va_acc,  epoch)
        writer.add_scalar('f1/train',   tr_f1,   epoch)
        writer.add_scalar('f1/val',     va_f1,   epoch)

        log['train'].append({'epoch': epoch, 'loss': tr_loss, 'acc': tr_acc, 'f1': tr_f1})
        log['val'].append({'epoch': epoch, 'loss': va_loss, 'acc': va_acc, 'f1': va_f1})
        print(f"[{epoch:03d}] train: loss={tr_loss:.4f} acc={tr_acc:.2f}% f1={tr_f1:.3f} | "
              f"val: loss={va_loss:.4f} acc={va_acc:.2f}% f1={va_f1:.3f}")

        improved = va_acc > best_acc
        if improved:
            best_acc = va_acc
            torch.save(model.state_dict(), best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print(f"[EARLY STOP] no improvement for {patience} epochs. best val acc={best_acc:.2f}%")
            break

    # 保存日志
    with open(os.path.join(args.save_dir, 'train_log.json'), 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    writer.close()
    print(f"[DONE] Best val acc = {best_acc:.2f}% | saved to {best_path}")


if __name__ == '__main__':
    main()
