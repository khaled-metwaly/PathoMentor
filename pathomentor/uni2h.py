"""UNI2-h loading and dense native-resolution token extraction (PyTorch). Used in training only.

UNI2-h is gated (MahmoodLab/UNI2-h on Hugging Face, CC-BY-NC-ND 4.0). Request access there and pass your
own token with --hf-token or the HF_TOKEN environment variable.
"""
import os

import numpy as np
from PIL import Image

TILE, WIN, NWIN, TOK = 448, 224, 2, 16
GRID = NWIN * TOK
UNI2_DIM = 1536


def resolve_hf_token(cli_token=None):
    return cli_token or os.environ.get("HF_TOKEN")


def load_uni2h(device, hf_token=None):
    import timm
    import torch
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    if not hf_token:
        raise SystemExit("No Hugging Face token: pass --hf-token or set HF_TOKEN "
                         "(access to MahmoodLab/UNI2-h must be granted on huggingface.co)")
    from huggingface_hub import login

    login(token=hf_token)
    kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=UNI2_DIM,
              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
              act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
    model = timm.create_model("hf_hub:MahmoodLab/UNI2-h", pretrained=True, **kw).to(device).eval()
    prep = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return model, prep, getattr(model, "num_prefix_tokens", 0)


def make_dense_tokens(model, prep, npref, device):
    """path -> (32, 32, 1536): the tile at 448 px, read as a 2x2 grid of native 224 px windows."""
    import torch

    @torch.inference_mode()
    def dense_tokens(path):
        im = Image.open(path).convert("RGB")
        if im.size != (TILE, TILE):
            im = im.resize((TILE, TILE))      # 256 tiles are upscaled to the 448-equivalent view
        wins = [prep(im.crop((wx * WIN, wy * WIN, (wx + 1) * WIN, (wy + 1) * WIN)))
                for wy in range(NWIN) for wx in range(NWIN)]
        f = model.forward_features(torch.stack(wins).to(device))[:, npref:, :]
        f = f.reshape(NWIN * NWIN, TOK, TOK, UNI2_DIM).float().cpu().numpy()
        grid = np.zeros((GRID, GRID, UNI2_DIM), np.float32)
        i = 0
        for wy in range(NWIN):
            for wx in range(NWIN):
                grid[wy * TOK:(wy + 1) * TOK, wx * TOK:(wx + 1) * TOK] = f[i]
                i += 1
        return grid

    return dense_tokens
