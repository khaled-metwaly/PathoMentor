"""SegNeXt-S encoder (MSCAN-S, re-implemented in Keras after mmsegmentation mscan.py) + FPN head."""
from tensorflow.keras import Input, layers, models

from .. import NUM_CLASSES
from .layers import GELU, CaffeToRGB255, ImageNetNorm, LayerScale, fpn_head

MSCAN_S = dict(dims=(64, 128, 320, 512), depths=(2, 2, 4, 2), mlp=(8, 8, 4, 4))


def _bn(name):
    return layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name=name)


def _dw(k, name):
    return layers.DepthwiseConv2D(k, padding="same", name=name)


def _s2conv(x, ch, name):
    # PyTorch Conv2d(k=3, s=2, p=1): symmetric padding
    x = layers.ZeroPadding2D(1, name=name + "_pad")(x)
    return layers.Conv2D(ch, 3, strides=2, padding="valid", name=name)(x)


def _block(x, dim, ratio, nm):
    s0 = x
    y = _bn(nm + "_norm1")(x)
    sc = y
    y = layers.Conv2D(dim, 1, name=nm + "_proj1")(y)
    y = GELU(name=nm + "_act1")(y)
    u = y
    a = _dw(5, nm + "_conv0")(y)
    a0 = _dw((7, 1), nm + "_conv0_2")(_dw((1, 7), nm + "_conv0_1")(a))
    a1 = _dw((11, 1), nm + "_conv1_2")(_dw((1, 11), nm + "_conv1_1")(a))
    a2 = _dw((21, 1), nm + "_conv2_2")(_dw((1, 21), nm + "_conv2_1")(a))
    a = layers.Add(name=nm + "_asum")([a, a0, a1, a2])
    a = layers.Conv2D(dim, 1, name=nm + "_conv3")(a)
    y = layers.Multiply(name=nm + "_gate")([a, u])
    y = layers.Conv2D(dim, 1, name=nm + "_proj2")(y)
    y = layers.Add(name=nm + "_attn_res")([y, sc])
    y = LayerScale(name=nm + "_ls1")(y)
    x = layers.Add(name=nm + "_res1")([s0, y])
    z = _bn(nm + "_norm2")(x)
    z = layers.Conv2D(dim * ratio, 1, name=nm + "_fc1")(z)
    z = _dw(3, nm + "_dw")(z)
    z = GELU(name=nm + "_act2")(z)
    z = layers.Conv2D(dim, 1, name=nm + "_fc2")(z)
    z = LayerScale(name=nm + "_ls2")(z)
    return layers.Add(name=nm + "_out")([x, z])


def build_mscan_s(image_size, name="mscan_s"):
    dims, depths, mlp = MSCAN_S["dims"], MSCAN_S["depths"], MSCAN_S["mlp"]
    inp = Input(shape=(image_size, image_size, 3), name="mscan_input")
    x = _s2conv(inp, dims[0] // 2, "stem_conv1")
    x = GELU(name="stem_act")(_bn("stem_bn1")(x))
    x = _bn("stem_bn2")(_s2conv(x, dims[0], "stem_conv2"))
    outs = []
    for i in range(4):
        if i > 0:
            x = _bn("embed%d_bn" % (i + 1))(_s2conv(x, dims[i], "embed%d_conv" % (i + 1)))
        for j in range(depths[i]):
            x = _block(x, dims[i], mlp[i], "s%db%d" % (i + 1, j))
        x = layers.LayerNormalization(epsilon=1e-5, name="s%d_ln" % (i + 1))(x)
        outs.append(x)
    return models.Model(inp, outs, name=name)


def port_plan():
    """(keras layer, kind, PyTorch key prefix) for the official mmsegmentation MSCAN-S checkpoint."""
    plan = [("stem_conv1", "conv", "patch_embed1.proj.0"), ("stem_bn1", "bn", "patch_embed1.proj.1"),
            ("stem_conv2", "conv", "patch_embed1.proj.3"), ("stem_bn2", "bn", "patch_embed1.proj.4")]
    for i in range(4):
        if i > 0:
            plan += [("embed%d_conv" % (i + 1), "conv", "patch_embed%d.proj" % (i + 1)),
                     ("embed%d_bn" % (i + 1), "bn", "patch_embed%d.norm" % (i + 1))]
        for j in range(MSCAN_S["depths"][i]):
            k = "s%db%d" % (i + 1, j)
            t = "block%d.%d" % (i + 1, j)
            a = t + ".attn."
            g = a + "spatial_gating_unit."
            plan += [(k + "_norm1", "bn", t + ".norm1"), (k + "_proj1", "conv", a + "proj_1")]
            plan += [(k + "_" + c, "dw", g + c) for c in
                     ("conv0", "conv0_1", "conv0_2", "conv1_1", "conv1_2", "conv2_1", "conv2_2")]
            plan += [(k + "_conv3", "conv", g + "conv3"), (k + "_proj2", "conv", a + "proj_2"),
                     (k + "_ls1", "ls", t + ".layer_scale_1"), (k + "_norm2", "bn", t + ".norm2"),
                     (k + "_fc1", "conv", t + ".mlp.fc1"), (k + "_dw", "dw", t + ".mlp.dwconv"),
                     (k + "_fc2", "conv", t + ".mlp.fc2"), (k + "_ls2", "ls", t + ".layer_scale_2")]
        plan.append(("s%d_ln" % (i + 1), "ln", "norm%d" % (i + 1)))
    return plan


def build_segnext_s(image_size=448, num_classes=NUM_CLASSES, imagenet=True):
    inp = Input(shape=(image_size, image_size, 3), name="w_input")
    x = ImageNetNorm(name="w_imagenet_norm")(CaffeToRGB255(name="w_caffe_to_rgb255")(inp))
    enc = build_mscan_s(image_size)
    if imagenet:
        from .pretrained import load_mscan_s

        load_mscan_s(enc)
    return models.Model(inp, fpn_head(enc(x), image_size, num_classes), name="SegNeXtS_FPN")
