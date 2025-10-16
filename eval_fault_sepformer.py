import os, numpy as np, pandas as pd, torch, yaml
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
from models.SepReformer_Base_WSJ0.modules.module import AudioEncoder, FeatureProjector, Separator
from train_fault_sepformer import FaultSepReformerClassifier, AlignedH5Dataset

save_dir = r'.\checkpoints\fault_sepformer'
csv_val  = os.path.join(save_dir, 'val_split.csv')
h5_path  = r'.\data\source_DE_aligned_signals.h5'
classes  = np.load(os.path.join(save_dir, 'label_encoder.npy'), allow_pickle=True)
label2id = {c:i for i,c in enumerate(classes)}

with open(r'.\models\SepReformer_Base_WSJ0\configs.yaml','r',encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}
mod_enc = cfg.get('module_audio_enc', {})
mod_prj = cfg.get('module_feature_projector', {})
mod_sep = cfg.get('module_separator', {})
def dig_num_spks(d):
    if isinstance(d, dict):
        if 'num_spks' in d: return d['num_spks']
        for v in d.values():
            x = dig_num_spks(v)
            if x is not None: return x
    return None
num_spks = dig_num_spks(cfg) or 2

ds = AlignedH5Dataset(csv_val, h5_path, label2id, is_train=False, cache_signals=True)
loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = FaultSepReformerClassifier(mod_enc, mod_prj, mod_sep, num_classes=len(classes), num_spks=num_spks).to(device)
state = torch.load(os.path.join(save_dir,'best_model.pth'), map_location=device)
model.load_state_dict(state); model.eval()

preds, gts = [], []
with torch.no_grad():
    for xb, yb in loader:
        xb = xb.to(device)
        preds.append(model(xb).argmax(1).cpu().numpy())
        gts.append(yb.numpy())
preds = np.concatenate(preds); gts = np.concatenate(gts)

cm = confusion_matrix(gts, preds)
pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(save_dir,'val_confusion_matrix.csv'))
print("Confusion matrix saved to val_confusion_matrix.csv")
print(classification_report(gts, preds, target_names=list(classes)))
