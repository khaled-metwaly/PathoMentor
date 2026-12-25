"""VGG-16 FCN-8s (Amgad et al. 2019 architecture, after tensorflow-fcn fcn8_vgg.py), in Keras."""
import math

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Input, layers, models

from .. import NUM_CLASSES

VGG_BLOCKS = [(1, [64, 64]), (2, [128, 128]), (3, [256, 256, 256]), (4, [512, 512, 512]), (5, [512, 512, 512])]


class BilinearInit(keras.initializers.Initializer):
    def __init__(self, ksize, ch):
        self.k, self.ch = int(ksize), int(ch)

    def __call__(self, shape, dtype=None):
        f = math.ceil(self.k / 2.0)
        c = (2 * f - 1 - f % 2) / (2.0 * f)
        bil = np.array([[(1 - abs(x / f - c)) * (1 - abs(y / f - c)) for y in range(self.k)]
                        for x in range(self.k)], np.float32)
        w = np.zeros([self.k, self.k, self.ch, self.ch], np.float32)
        for i in range(self.ch):
            w[:, :, i, i] = bil
        return tf.constant(w, dtype=dtype or tf.float32)

    def get_config(self):
        return {"ksize": self.k, "ch": self.ch}


class UpScore(layers.Layer):
    """Transposed convolution whose output size is taken from a skip tensor."""

    def __init__(self, ch, ksize, stride, **kw):
        super().__init__(**kw)
        self.ch, self.k, self.s = int(ch), int(ksize), int(stride)

    def build(self, input_shape):
        self.up_filter = self.add_weight(name="up_filter", shape=(self.k, self.k, self.ch, self.ch),
                                         initializer=BilinearInit(self.k, self.ch), trainable=True)

    def call(self, inputs):
        x, skip = inputs
        sh = tf.shape(skip)
        out_shape = tf.stack([tf.shape(x)[0], sh[1], sh[2], tf.constant(self.ch)])
        y = tf.nn.conv2d_transpose(x, tf.cast(self.up_filter, x.dtype), out_shape,
                                   strides=[1, self.s, self.s, 1], padding="SAME")
        y.set_shape([None, skip.shape[1], skip.shape[2], self.ch])
        return y

    def compute_output_shape(self, input_shape):
        xs, ss = input_shape
        return (xs[0], ss[1], ss[2], self.ch)


def _tn(std):
    return keras.initializers.TruncatedNormal(stddev=std)


def build_fcn8s(image_size=448, num_classes=NUM_CLASSES, imagenet=True, fc_width=4096):
    # fully convolutional: the input size is left open so the BCSS recipe can train on crops
    inp = Input(shape=(None, None, 3), name="w_input")
    x, pools = inp, {}
    for b, chs in VGG_BLOCKS:
        for j, ch in enumerate(chs):
            x = layers.Conv2D(ch, 3, padding="same", activation="relu", name="conv%d_%d" % (b, j + 1))(x)
        x = layers.MaxPooling2D(2, strides=2, padding="same", name="pool%d" % b)(x)
        pools[b] = x
    x = layers.Conv2D(fc_width, 7, padding="same", activation="relu", name="fc6")(x)
    x = layers.Dropout(0.5, name="drop6")(x)
    x = layers.Conv2D(fc_width, 1, padding="same", activation="relu", name="fc7")(x)
    x = layers.Dropout(0.5, name="drop7")(x)
    sfr = layers.Conv2D(num_classes, 1, padding="same", kernel_initializer=_tn((2.0 / fc_width) ** 0.5),
                        name="score_fr")(x)
    u2 = UpScore(num_classes, 4, 2, name="upscore2")([sfr, pools[4]])
    sp4 = layers.Conv2D(num_classes, 1, padding="same", kernel_initializer=_tn(0.001), name="score_pool4")(pools[4])
    u4 = UpScore(num_classes, 4, 2, name="upscore4")([layers.Add(name="fuse_pool4")([u2, sp4]), pools[3]])
    sp3 = layers.Conv2D(num_classes, 1, padding="same", kernel_initializer=_tn(0.0001), name="score_pool3")(pools[3])
    logits = UpScore(num_classes, 16, 8, name="upscore32")([layers.Add(name="fuse_pool3")([u4, sp3]), inp])
    model = models.Model(inp, logits, name="VGG16_FCN8")
    if imagenet:
        from .pretrained import load_vgg16

        load_vgg16(model)
    return model
