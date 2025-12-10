import os, numpy as np
import pydicom
from scipy.ndimage import zoom
import cv2
from typing import Tuple, Dict

def load_dicom_series(folder: str) -> Tuple[np.ndarray, Dict]:
    files = [os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith('.dcm')]
    if len(files)==0:
        raise ValueError("No DICOM files found in folder: " + folder)
    ds = [pydicom.dcmread(f) for f in files]
    ds.sort(key=lambda d: float(getattr(d,'SliceLocation',0.0)) if hasattr(d,'SliceLocation') else 0.0)
    imgs = np.stack([d.pixel_array.astype(np.float32) for d in ds], axis=0)
    try:
        imgs = imgs * float(ds[0].RescaleSlope) + float(ds[0].RescaleIntercept)
    except Exception:
        pass
    meta = {
        "pixel_spacing": getattr(ds[0],'PixelSpacing',[1.0,1.0]),
        "slice_thickness": float(getattr(ds[0],'SliceThickness',1.0)),
        "shape": imgs.shape
    }
    return imgs, meta

def resample_volume(vol: np.ndarray, meta: Dict, target_inplane:float=0.7, target_thickness:float=None):
    ps = meta.get('pixel_spacing',[1.0,1.0])
    st = meta.get('slice_thickness',1.0)
    y_scale = ps[0]/target_inplane
    x_scale = ps[1]/target_inplane
    if target_thickness is None:
        z_scale = 1.0
    else:
        z_scale = st/target_thickness
    zoom_factors = (z_scale, y_scale, x_scale)
    vol_rs = zoom(vol, zoom_factors, order=1)
    return vol_rs

def window_image(img: np.ndarray, wl:int, ww:int):
    low = wl - ww/2.0
    high = wl + ww/2.0
    img = np.clip(img, low, high)
    img = (img - low) / (high - low + 1e-8)
    return (img*255).astype(np.uint8)

def crop_centered(img: np.ndarray, center: tuple, size: int):
    h,w = img.shape
    x,y = int(center[0]), int(center[1])
    half = size//2
    x0 = max(0, x-half); x1 = min(w, x+half)
    y0 = max(0, y-half); y1 = min(h, y+half)
    crop = np.zeros((size,size), dtype=img.dtype)
    c = img[y0:y1, x0:x1]
    cy0 = half - (y - y0)
    cx0 = half - (x - x0)
    crop[cy0:cy0+c.shape[0], cx0:cx0+c.shape[1]] = c
    return crop

def build_2_5d_stacks(vol: np.ndarray, k:int=5):
    z,h,w = vol.shape
    half = k//2
    stacks = []
    for i in range(z):
        idxs = [min(max(0, i + j), z-1) for j in range(-half, half+1)]
        stacks.append(vol[idxs,:,:])
    return stacks
