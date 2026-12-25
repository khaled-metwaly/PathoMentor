"""Layers shared by the model builders (identical to the paper notebooks)."""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .. import NUM_CLASSES

CAFFE_MEAN = np.array([103.939, 116.779, 123.68], np.float32)          # BGR
IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], np.float32)        # RGB, 0-255
IMAGENET_STD = np.array([58.395, 57.12, 57.375], np.float32)
FPN_CH, PPM_CH, PPM_SCALES = 256, 128, (1, 2, 3, 6)


class ConvBlock(layers.Layer):
    def __init__(self, filters, kernel_size=1, dilation_rate=1, **kw):
        super().__init__(**kw)
        self.conv = layers.Conv2D(filters, kernel_size, dilation_rate=dilation_rate,
                                  padding="same", use_bias=False, kernel_initializer="he_normal")
        self.bn = layers.BatchNormalization()

    def call(self, x, training=False):
        return tf.nn.relu(self.bn(self.conv(x), training=training))


class ASPP(layers.Layer):
    def __init__(self, filters=256, **kw):
        super().__init__(**kw)
        self.c1 = ConvBlock(filters, 1)
        self.c6 = ConvBlock(filters, 3, 6)
        self.c12 = ConvBlock(filters, 3, 12)
        self.c18 = ConvBlock(filters, 3, 18)
        self.gap = layers.GlobalAveragePooling2D()
        self.pc = ConvBlock(filters, 1)
        self.fuse = ConvBlock(filters, 1)

    def call(self, x, training=False):
        d = tf.shape(x)
        p = self.gap(x)
        p = tf.reshape(p, [-1, 1, 1, tf.shape(p)[-1]])
        p = self.pc(p, training=training)
        p = tf.image.resize(p, (d[1], d[2]))
        out = layers.concatenate([self.c1(x, training=training), self.c6(x, training=training),
                                  self.c12(x, training=training), self.c18(x, training=training), p])
        return self.fuse(out, training=training)


# The data pipeline always yields the ResNet-50 "caffe" tensor (BGR, mean-subtracted).
# Each encoder converts it to its own input convention inside the model.
class CaffeToRGB255(layers.Layer):
    def call(self, x):
        return (x + tf.constant(CAFFE_MEAN, x.dtype))[..., ::-1]


class ImageNetNorm(layers.Layer):
    def call(self, x):
        return (x - tf.constant(IMAGENET_MEAN, x.dtype)) / tf.constant(IMAGENET_STD, x.dtype)


class CaffeToHalfNorm(layers.Layer):
    """caffe tensor -> RGB in [-1, 1] (mean 0.5 / std 0.5), the ViT-S input convention."""

    def call(self, x):
        rgb = (x + tf.constant(CAFFE_MEAN, x.dtype))[..., ::-1]
        return rgb / tf.constant(127.5, x.dtype) - tf.constant(1.0, x.dtype)


def gelu(x):
    """Exact GELU (= torch.nn.GELU)."""
    return 0.5 * x * (1.0 + tf.math.erf(x * tf.constant(0.7071067811865476, x.dtype)))


class GELU(layers.Layer):
    def call(self, x):
        return gelu(x)


class LayerScale(layers.Layer):
    def __init__(self, init=1e-2, **kw):
        super().__init__(**kw)
        self.init = init

    def build(self, shape):
        self.gamma = self.add_weight(name="gamma", shape=(int(shape[-1]),),
                                     initializer=keras.initializers.Constant(self.init), trainable=True)

    def call(self, x):
        return x * tf.cast(self.gamma, x.dtype)


class AdaptiveAvgPool(layers.Layer):
    """Adaptive average pooling with the PyTorch window rule (works when the size is not divisible)."""

    def __init__(self, out, **kw):
        super().__init__(**kw)
        self.out = int(out)

    def build(self, shape):
        def mat(n):
            m = np.zeros((self.out, n), np.float32)
            for i in range(self.out):
                a = (i * n) // self.out
                b = -((-(i + 1) * n) // self.out)
                m[i, a:b] = 1.0 / (b - a)
            return tf.constant(m)

        self.ph = mat(int(shape[1]))
        self.pw = mat(int(shape[2]))

    def call(self, x):
        return tf.einsum("ph,bhwc,qw->bpqc", tf.cast(self.ph, x.dtype), x, tf.cast(self.pw, x.dtype))


def up(x, f):
    return layers.UpSampling2D(size=(f, f), interpolation="bilinear")(x)


def fpn_head(feats, image_size, num_classes=NUM_CLASSES):
    """UPerNet-lite head on strides 4/8/16/32: pyramid pooling + top-down FPN, classifier at stride 4."""
    c1, c2, c3, c4 = feats
    h4, w4 = int(c4.shape[1]), int(c4.shape[2])
    if h4 != image_size // 32 or int(c1.shape[1]) != image_size // 4:
        raise ValueError(f"FPN head expects strides 4..32, got {[tuple(f.shape) for f in feats]}")
    ppm = [c4]
    for s in PPM_SCALES:
        p = AdaptiveAvgPool(s)(c4)
        p = ConvBlock(PPM_CH, 1)(p)
        ppm.append(layers.Resizing(h4, w4, interpolation="bilinear")(p))
    p4 = ConvBlock(FPN_CH, 3)(layers.Concatenate()(ppm))
    l3 = ConvBlock(FPN_CH, 1)(c3)
    l2 = ConvBlock(FPN_CH, 1)(c2)
    l1 = ConvBlock(FPN_CH, 1)(c1)
    p3 = layers.Add()([l3, up(p4, 2)])
    p2 = layers.Add()([l2, up(p3, 2)])
    p1 = layers.Add()([l1, up(p2, 2)])
    f3 = ConvBlock(FPN_CH, 3)(p3)
    f2 = ConvBlock(FPN_CH, 3)(p2)
    f1 = ConvBlock(FPN_CH, 3)(p1)
    x = layers.Concatenate()([f1, up(f2, 2), up(f3, 4), up(p4, 8)])
    x = ConvBlock(FPN_CH, 1)(x)
    x = layers.Conv2D(num_classes, 1, padding="same")(x)
    return up(x, image_size // int(x.shape[1]))
