"""Model registry: every student of the paper is selected with --model and --init."""
from .deeplab import build_deeplabv3plus

# name -> (label, allowed --init values; the first is the default, recipe overrides)
MODELS = {
    "deeplabv3plus": ("DeepLabV3+ (ResNet-50)", ("imagenet", "none"), {}),
    "fcn8s": ("FCN-8s (VGG-16)", ("imagenet", "none"),
              dict(lr=1e-5, epochs=99, patience=5, rlr_patience=2)),
    "segnext_s": ("SegNeXt-S (MSCAN-S + FPN)", ("imagenet", "none"), {}),
    "convnext_t": ("ConvNeXt-T + FPN", ("imagenet", "none"), {}),
    "vit_s16": ("ViT-S/16 + neck + FPN", ("imagenet21k", "distillpath", "aligned", "none"), {}),
}


def default_init(model):
    return MODELS[model][1][0]


def build_model(model="deeplabv3plus", image_size=448, init=None, init_weights=None, **kw):
    """Build a student. `init` selects the pretrained encoder; 'none' = random (offline tests)."""
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}' (choose from {', '.join(MODELS)})")
    init = init or default_init(model)
    if init not in MODELS[model][1]:
        raise ValueError(f"--init {init} is not available for {model} (choose from {', '.join(MODELS[model][1])})")
    if model == "vit_s16":
        from .vit import build_vit_s16

        return build_vit_s16(image_size, init=init, encoder_weights=init_weights, **kw)
    imagenet = init == "imagenet"
    if model == "deeplabv3plus":
        net = build_deeplabv3plus(image_size, imagenet=imagenet, **kw)
    elif model == "fcn8s":
        from .fcn import build_fcn8s

        net = build_fcn8s(image_size, imagenet=imagenet, **kw)
    elif model == "segnext_s":
        from .segnext import build_segnext_s

        net = build_segnext_s(image_size, imagenet=imagenet, **kw)
    else:
        from .convnext import build_convnext_t

        net = build_convnext_t(image_size, imagenet=imagenet, **kw)
    if init_weights:
        net.load_weights(init_weights)
    return net
