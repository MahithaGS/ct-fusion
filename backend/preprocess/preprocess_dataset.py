# backend/preprocess/preprocess_dataset.py
import os, argparse, numpy as np
from backend.utils.dicom_utils import load_dicom_series, resample_volume, build_2_5d_stacks, crop_centered

def process_study(dicom_folder, out_folder, config):
    vol, meta = load_dicom_series(dicom_folder)
    vol_rs = resample_volume(vol, meta, target_inplane=config['inplane'], target_thickness=config['thickness'])
    stacks = build_2_5d_stacks(vol_rs, k=config['k_slices'])
    # build imgs (S,1,H,W) and stats (S,4)
    imgs = []
    stats = []
    for s in stacks:
        central = s[s.shape[0]//2]
        clip = np.clip(central, config['clip_min'], config['clip_max'])
        clip = (clip - config['clip_min']) / (config['clip_max'] - config['clip_min'] + 1e-8)
        # resize to input_size
        import cv2
        clip_resized = cv2.resize(clip, (config['input_size'], config['input_size']))
        imgs.append(clip_resized[None,:,:])
        stats.append([float(clip.mean()), float(clip.std()), float(meta.get('slice_thickness',1.0)), 0.0])
    imgs = np.stack(imgs)[:,None,:,:]  # (S,1,H,W)
    stats = np.stack(stats)  # (S,4)
    basename = os.path.basename(os.path.normpath(dicom_folder))
    out_path = os.path.join(out_folder, f"{basename}.npz")
    np.savez_compressed(out_path, imgs=imgs.astype(np.float32), stats=stats.astype(np.float32))
    return out_path

def main(args):
    os.makedirs(args.out, exist_ok=True)
    manifest_lines = []
    for root, dirs, files in os.walk(args.input):
        if any(f.lower().endswith('.dcm') for f in files):
            try:
                outp = process_study(root, args.out, {
                    'inplane': args.inplane,
                    'thickness': args.thickness,
                    'k_slices': args.k,
                    'clip_min': args.clip_min,
                    'clip_max': args.clip_max,
                    'input_size': args.input_size
                })
                label = 0  # set per dataset mapping (replace with real label lookup)
                manifest_lines.append(f"{outp},{label}\\n")
            except Exception as e:
                print("Failed:", root, e)
    with open(os.path.join(args.out, 'manifest.csv'),'w') as f:
        f.writelines(manifest_lines)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--inplane', type=float, default=0.7)
    parser.add_argument('--thickness', type=float, default=None)
    parser.add_argument('--clip_min', type=float, default=-100)
    parser.add_argument('--clip_max', type=float, default=200)
    parser.add_argument('--input_size', type=int, default=224)
    args = parser.parse_args()
    main(args)
