"""ViT-S/16 (timm vit_small_patch16_224 semantics) with a multi-level neck and the FPN head."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Input, layers, models

from .. import NUM_CLASSES
from .layers import GELU, CaffeToHalfNorm, fpn_head, gelu

DIM, PATCH, DEPTH, HEADS = 384, 16, 12, 6
TAPS = (3, 5, 7, 11)      # 0-based blocks read by the neck


class ClsPos(layers.Layer):
    def __init__(self, dim, n_tok, **kw):
        super().__init__(**kw)
        self.dim, self.n_tok = dim, n_tok

    def build(self, shape):
        self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, self.dim), initializer="zeros")
        self.pos_embed = self.add_weight(name="pos_embed", shape=(1, self.n_tok + 1, self.dim),
                                         initializer=keras.initializers.TruncatedNormal(stddev=0.02))

    def call(self, x):
        c = tf.repeat(tf.cast(self.cls_token, x.dtype), tf.shape(x)[0], axis=0)
        return tf.concat([c, x], 1) + tf.cast(self.pos_embed, x.dtype)


class ViTBlock(layers.Layer):
    def __init__(self, dim=DIM, heads=HEADS, mlp_ratio=4, eps=1e-6, **kw):
        super().__init__(**kw)
        self.dim, self.h = dim, heads
        self.n1 = layers.LayerNormalization(epsilon=eps, name="norm1")
        self.qkv = layers.Dense(3 * dim, name="qkv")
        self.proj = layers.Dense(dim, name="proj")
        self.n2 = layers.LayerNormalization(epsilon=eps, name="norm2")
        self.fc1 = layers.Dense(mlp_ratio * dim, name="fc1")
        self.fc2 = layers.Dense(dim, name="fc2")

    def call(self, x):
        b, n, hd = tf.shape(x)[0], tf.shape(x)[1], self.dim // self.h
        qkv = tf.reshape(self.qkv(self.n1(x)), [b, n, 3, self.h, hd])
        q, k, v = tf.unstack(tf.transpose(qkv, [2, 0, 3, 1, 4]), axis=0)
        a = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) * tf.constant(hd ** -0.5, x.dtype), axis=-1)
        x = x + self.proj(tf.reshape(tf.transpose(tf.matmul(a, v), [0, 2, 1, 3]), [b, n, self.dim]))
        return x + self.fc2(gelu(self.fc1(self.n2(x))))


def build_vit_encoder(image_size, name="vits16"):
    """Outputs the 12 block outputs followed by the final-normalised tokens (class token first)."""
    g = image_size // PATCH
    inp = Input((image_size, image_size, 3), name=name + "_input")
    t = layers.Conv2D(DIM, PATCH, PATCH, padding="valid", name=name + "_patch_embed")(inp)
    t = ClsPos(DIM, g * g, name=name + "_cls_pos")(layers.Reshape((g * g, DIM))(t))
    outs = []
    for i in range(DEPTH):
        t = ViTBlock(name=name + "_block%d" % i)(t)
        outs.append(t)
    outs.append(layers.LayerNormalization(epsilon=1e-6, name=name + "_norm")(t))
    return models.Model(inp, outs, name=name)


def build_vit_s16(image_size=448, num_classes=NUM_CLASSES, init="imagenet21k", encoder_weights=None):
    """init: imagenet21k | distillpath | aligned | none. `aligned` needs encoder_weights (from pathomentor.align)."""
    inp = Input(shape=(image_size, image_size, 3), name="w_input")
    enc = build_vit_encoder(image_size)
    if init in ("imagenet21k", "distillpath"):
        from .pretrained import load_vit

        load_vit(enc, init, image_size)
    elif init == "aligned":
        if not encoder_weights:
            raise ValueError("--init aligned needs --init-weights <aligned encoder .weights.h5> (see pathomentor.align)")
        enc.load_weights(encoder_weights)
    elif init != "none":
        raise ValueError(f"unknown ViT-S init '{init}'")
    outs = enc(CaffeToHalfNorm(name="v32_caffe_to_halfnorm")(inp))
    g = image_size // PATCH
    taps = [layers.Reshape((g, g, DIM), name="v32_tap%d" % i)(
        layers.Lambda(lambda t: t[:, 1:, :], name="v32_drop_cls%d" % i)(outs[i])) for i in TAPS]
    f4 = layers.Conv2DTranspose(DIM, 2, 2, name="v32_neck_s4_up1")(taps[0])
    f4 = GELU(name="v32_neck_s4_gelu")(layers.BatchNormalization(name="v32_neck_s4_bn")(f4))
    f4 = layers.Conv2DTranspose(DIM, 2, 2, name="v32_neck_s4_up2")(f4)
    f8 = layers.Conv2DTranspose(DIM, 2, 2, name="v32_neck_s8_up")(taps[1])
    f32 = layers.MaxPooling2D(2, name="v32_neck_s32_pool")(taps[3])
    return models.Model(inp, fpn_head([f4, f8, taps[2], f32], image_size, num_classes), name="ViTS16_FPN")
