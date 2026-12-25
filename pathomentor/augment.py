"""Tile augmentation of the paper (NumPy only, shared by the TensorFlow and PyTorch paths)."""
import numpy as np
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv

# ---------------------------------------------------------------------------
# Augmentation (ported verbatim from the paper notebooks).
# Photometric ops never move pixels, so the cached teacher grid stays aligned.
# Geometric ops (flip_lr / rot90) are applied identically to image, mask and
# teacher grid.  No vertical flip is used.
# photometric codes: 0=identity 1=stain_jitter 2=hed_jitter 3=brightness_contrast 4=hue_sat
# geometric codes  : 0=none     1=flip_lr      2=rot90
# ---------------------------------------------------------------------------
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],
                          [0.07, 0.99, 0.11],
                          [0.27, 0.57, 0.78]], np.float32)
_HED_FROM_RGB = np.linalg.inv(_RGB_FROM_HED).astype(np.float32)
HED_SIGMA_A = 0.05
HED_SIGMA_B = 0.05


def _hed_perturb(img_u8, rs, channels):
    od = -np.log((img_u8.astype(np.float32) + 1.0) / 256.0)
    hed = od.reshape(-1, 3) @ _HED_FROM_RGB
    for c in channels:
        a = rs.uniform(1.0 - HED_SIGMA_A, 1.0 + HED_SIGMA_A)
        b = rs.uniform(-HED_SIGMA_B, HED_SIGMA_B)
        hed[:, c] = hed[:, c] * a + b
    od2 = hed @ _RGB_FROM_HED
    out = np.exp(-od2) * 256.0 - 1.0
    return np.clip(out, 0, 255).reshape(img_u8.shape).astype(np.uint8)


def photo_aug(img_u8, code, seed):
    code = int(code)
    if code == 0:
        return img_u8
    rs = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    if code == 1:
        return _hed_perturb(img_u8, rs, (0, 1))
    if code == 2:
        return _hed_perturb(img_u8, rs, (0, 1, 2))
    if code == 3:
        c = rs.uniform(0.8, 1.2)
        b = rs.uniform(-20.0, 20.0)
        out = (img_u8.astype(np.float32) - 128.0) * c + 128.0 + b
        return np.clip(out, 0, 255).astype(np.uint8)
    if code == 4:
        hsv = rgb_to_hsv(img_u8.astype(np.float32) / 255.0)
        hsv[..., 0] = (hsv[..., 0] + rs.uniform(-0.05, 0.05)) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * rs.uniform(0.8, 1.2), 0.0, 1.0)
        return np.clip(hsv_to_rgb(hsv) * 255.0, 0, 255).astype(np.uint8)
    return img_u8


def geo_numpy(a, code):
    if code == 1:
        return a[:, ::-1]
    if code == 2:
        return np.rot90(a, 1, axes=(0, 1))
    return a
