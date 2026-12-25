"""Download public pretrained weights and copy them into the Keras encoders.

Nothing here ships weights with the repository; each file is fetched from its original source
and stays under that source's licence.
"""
import os

import numpy as np
from tensorflow import keras

MSCAN_URL = "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_s_20230227-f33ccdf2.pth"
VIT_REPOS = {
    "imagenet21k": ("timm/vit_small_patch16_224.augreg_in21k", "model.safetensors"),
    "distillpath": ("RamonK/DistillPath-KS16-UNI2h", "model.safetensors"),
}
_WRAPPERS = ("module.", "model.", "student.", "backbone.", "encoder.", "trunk.")


def _need(*mods):
    import importlib

    try:
        return [importlib.import_module(m) for m in mods]
    except ImportError as e:
        raise ImportError(f"loading these weights needs the optional packages: pip install -r requirements-ports.txt ({e})")


def _strip(sd):
    for p in _WRAPPERS:
        if sd and all(k.startswith(p) for k in sd):
            sd = {k[len(p):]: v for k, v in sd.items()}
    return sd


def resample_pos_embed(pos, grid):
    """(1, 1 + g0*g0, C) -> (1, 1 + grid*grid, C), bicubic as in timm.layers.resample_abs_pos_embed."""
    layers_, torch = _need("timm.layers", "torch")
    out = layers_.resample_abs_pos_embed(torch.from_numpy(pos.astype(np.float32)), new_size=(grid, grid),
                                         num_prefix_tokens=1)
    return out.numpy()


def vit_state_to_keras(enc, sd):
    """Copy a timm ViT-S/16 state dict (numpy arrays) into `build_vit_encoder`."""
    name = enc.name
    used = set()

    def g(k):
        used.add(k)
        return np.asarray(sd[k], np.float32)

    grid = int(round((int(enc.get_layer(name + "_cls_pos").pos_embed.shape[1]) - 1) ** 0.5))
    enc.get_layer(name + "_patch_embed").set_weights(
        [g("patch_embed.proj.weight").transpose(2, 3, 1, 0), g("patch_embed.proj.bias")])
    pos = g("pos_embed")
    if pos.shape[1] != 1 + grid * grid:
        pos = resample_pos_embed(pos, grid)
    enc.get_layer(name + "_cls_pos").set_weights([g("cls_token"), pos])

    def norm(layer, key):
        layer.set_weights([g(key + ".weight"), g(key + ".bias")])

    def dense(layer, key):
        layer.set_weights([g(key + ".weight").T, g(key + ".bias")])

    for i in range(12):
        blk, k = enc.get_layer(name + "_block%d" % i), "blocks.%d." % i
        norm(blk.n1, k + "norm1")
        dense(blk.qkv, k + "attn.qkv")
        dense(blk.proj, k + "attn.proj")
        norm(blk.n2, k + "norm2")
        dense(blk.fc1, k + "mlp.fc1")
        dense(blk.fc2, k + "mlp.fc2")
    norm(enc.get_layer(name + "_norm"), "norm")
    left = [k for k in sd if k not in used and not k.startswith("head")]
    if left:
        raise ValueError(f"checkpoint tensors not ported: {left[:6]}")


def load_vit(enc, init, image_size=448):
    hub, st = _need("huggingface_hub", "safetensors.numpy")
    repo, fname = VIT_REPOS[init]
    path = hub.hf_hub_download(repo, fname)
    try:
        sd = st.load_file(path)
    except TypeError:       # bfloat16 tensors have no numpy dtype
        torch_st, = _need("safetensors.torch")
        sd = {k: v.float().numpy() for k, v in torch_st.load_file(path).items()}
    vit_state_to_keras(enc, _strip(sd))
    print(f"[init] ViT-S/16 <- hf://{repo}")


def mscan_state_to_keras(enc, sd):
    from .segnext import port_plan

    used = set()
    for kname, kind, pre in port_plan():
        layer = enc.get_layer(kname)

        def g(s):
            used.add(pre + "." + s)
            return sd[pre + "." + s]

        if kind == "conv":
            layer.set_weights([g("weight").transpose(2, 3, 1, 0), g("bias")])
        elif kind == "dw":
            layer.set_weights([g("weight").transpose(2, 3, 0, 1), g("bias")])
        elif kind == "bn":
            layer.set_weights([g("weight"), g("bias"), g("running_mean"), g("running_var")])
            used.add(pre + ".num_batches_tracked")
        elif kind == "ln":
            layer.set_weights([g("weight"), g("bias")])
        else:
            used.add(pre)
            layer.set_weights([sd[pre].reshape(-1)])
    left = [k for k in sd if k not in used]
    if left:
        raise ValueError(f"checkpoint tensors not ported: {left[:6]}")


def load_mscan_s(enc, checkpoint=None):
    torch, = _need("torch")
    path = checkpoint or os.environ.get("PATHOMENTOR_MSCAN_CKPT") or keras.utils.get_file(
        "mscan_s_20230227-f33ccdf2.pth", MSCAN_URL)
    ck = torch.load(path, map_location="cpu", weights_only=False)     # official OpenMMLab file
    sd = ck.get("state_dict", ck)
    sd = {k.replace(".mlp.dwconv.dwconv.", ".mlp.dwconv."): v.numpy() for k, v in _strip(sd).items()
          if not k.startswith("head")}
    mscan_state_to_keras(enc, sd)
    print("[init] MSCAN-S <- ImageNet-1k (OpenMMLab checkpoint)")


def load_vgg16(model):
    ref = keras.applications.VGG16(weights="imagenet", include_top=True)
    for b, n in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 3)):
        for j in range(n):
            model.get_layer("conv%d_%d" % (b, j + 1)).set_weights(ref.get_layer("block%d_conv%d" % (b, j + 1)).get_weights())
    k, bias = ref.get_layer("fc1").get_weights()
    model.get_layer("fc6").set_weights([k.reshape(7, 7, 512, 4096), bias])
    k, bias = ref.get_layer("fc2").get_weights()
    model.get_layer("fc7").set_weights([k.reshape(1, 1, 4096, 4096), bias])
    print("[init] VGG-16 <- ImageNet (keras.applications)")
