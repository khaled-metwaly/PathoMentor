import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .models import build_deeplabv3plus, build_model  # noqa: F401  (re-exported)


class DistillModel(keras.Model):
    # PathoMentor training wrapper: segmentation loss + alpha * soft-CE to the cached UNI2-h
    # soft class-map at a 32x32 grid.  Only `base` is kept for inference.
    def __init__(self, base, seg_loss_fn, image_size, teach_grid=32, kd_temp=1.0, **kw):
        super().__init__(**kw)
        self.base = base
        self.seg_loss_fn = seg_loss_fn
        self.teach_grid = int(teach_grid)
        self.kd_temp = float(kd_temp)
        self.alpha = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.pool = layers.AveragePooling2D(pool_size=image_size // teach_grid)

    def call(self, x, training=False):
        return self.base(x, training=training)

    def kd_loss(self, y, logits, tsoft):
        ls = self.pool(logits)                                    # [B,32,32,5]
        logp = tf.nn.log_softmax(ls / self.kd_temp, -1)
        ce = -tf.reduce_sum(tsoft * logp, -1)                     # soft cross-entropy
        y32 = tf.image.resize(tf.cast(y, tf.float32), [self.teach_grid, self.teach_grid], method="nearest")[..., 0]
        valid = tf.cast(y32 > 0, tf.float32)                      # distil on clinical cells only
        return tf.reduce_sum(ce * valid) / (tf.reduce_sum(valid) + 1e-6)

    def train_step(self, data):
        x, (y, tsoft) = data
        with tf.GradientTape() as tape:
            logits = self.base(x, training=True)
            ls = self.seg_loss_fn(y, logits)
            lkd = self.kd_loss(y, logits, tsoft)
            lt = ls + self.alpha * lkd
        g = tape.gradient(lt, self.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.trainable_variables))
        return {"loss": lt, "seg": ls, "kd": lkd, "alpha": tf.identity(self.alpha)}

    def test_step(self, data):
        x, y = data
        logits = self.base(x, training=False)
        return {"loss": self.seg_loss_fn(y, logits)}


def make_optimizer(lr, accum_steps, epsilon=1e-7):
    if accum_steps <= 1:
        return keras.optimizers.Adam(lr, epsilon=epsilon)
    try:
        return keras.optimizers.Adam(lr, epsilon=epsilon, gradient_accumulation_steps=accum_steps)
    except TypeError:
        print("[warn] this Keras has no gradient_accumulation_steps -> effective batch = physical batch")
        return keras.optimizers.Adam(lr, epsilon=epsilon)
