from fastapi import FastAPI, UploadFile, File
import torch
from pathlib import Path
from backend.utils.dicom_utils import load_dicom_series, resample_volume, build_2_5d_stacks
from backend.models.fusion import FusionModel
import zipfile, tempfile, os, numpy as np, cv2

app = FastAPI()
MODEL_DIR = Path('models')
MODEL_DIR.mkdir(exist_ok=True)
MODEL_TS = MODEL_DIR / 'fusion_ts.pt'
MODEL_CKPT = MODEL_DIR / 'fusion_ckpt.pth'

def load_model():
    if MODEL_TS.exists():
        try:
            m = torch.jit.load(str(MODEL_TS), map_location='cpu')
            m.eval()
            print('Loaded TorchScript model')
            return m
        except Exception as e:
            print('TorchScript load failed:', e)
    if MODEL_CKPT.exists():
        ckpt = torch.load(str(MODEL_CKPT), map_location='cpu')
        cfg = ckpt.get('config', {})
        model = FusionModel(n_classes=cfg.get('n_classes',2), K=cfg.get('K',3))
        model.load_state_dict(ckpt['model'])
        model.eval()
        print('Loaded state_dict checkpoint')
        return model
    print('No model found, initializing new FusionModel (untrained)')
    return FusionModel(n_classes=2, K=3)

model = load_model()

@app.get('/')
def index():
    return {'status':'ok','note':'Upload zipped DICOM folder to /infer/dicom'}

@app.post('/infer/dicom')
async def infer_dicom(file: UploadFile = File(...)):
    content = await file.read()
    tmp = tempfile.TemporaryDirectory()
    zpath = Path(tmp.name) / 'upload.zip'
    with open(zpath,'wb') as f: f.write(content)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp.name)
    dicom_folder = None
    for root, dirs, files in os.walk(tmp.name):
        if any(f.lower().endswith('.dcm') for f in files):
            dicom_folder = root; break
    if dicom_folder is None:
        return {'error':'no dicom found in archive'}
    vol, meta = load_dicom_series(dicom_folder)
    vol_rs = resample_volume(vol, meta, target_inplane=0.7, target_thickness=meta.get('slice_thickness',1.0))
    stacks = build_2_5d_stacks(vol_rs, k=5)
    stats_list = []
    imgs_list = []
    for s in stacks:
        stats = [float(s.mean()), float(s.std()), float(meta.get('slice_thickness',1.0)), 0.0]
        stats_list.append(stats)
        central = s[s.shape[0]//2]
        clip = np.clip(central, -100, 200)
        clip = (clip + 100) / 300.0
        clip = cv2.resize(clip, (224,224))
        imgs_list.append(clip[None,None,:,:].astype('float32'))
    stats_np = np.stack(stats_list)[None,...]
    imgs_np = np.stack(imgs_list)[None,...]
    with torch.no_grad():
        st = torch.from_numpy(stats_np)
        im = torch.from_numpy(imgs_np)
        logits, gates = model(st, im)
        probs = torch.softmax(logits, dim=1).cpu().numpy().tolist()
    return {'probs': probs, 'gates': gates.cpu().numpy().tolist()}
