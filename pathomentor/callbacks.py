import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import CLASS_SHORT, NUM_CLASSES
from .metrics import all_class_metrics, confusion


def predict_logits(model, imgs):
    out = model(imgs, training=False)
    return out[0] if isinstance(out, (list, tuple)) else out


class SegMetrics(keras.callbacks.Callback):
    # pooled validation metrics each epoch; writes val_fwiou etc. into logs so that
    # EarlyStopping / ReduceLROnPlateau / restore_best_weights all select on them
    KEYS = ["val_clinical_miou", "val_clin3", "val_fwiou", "val_dice", "val_recall"]

    def __init__(self, val_ds, eval_model=None):
        super().__init__()
        self.val = val_ds
        self.eval_model = eval_model
        self.hist = {k: [] for k in self.KEYS}

    def on_epoch_end(self, epoch, logs=None):
        net = self.eval_model or self.model
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        for imgs, masks in self.val:
            pr = tf.argmax(predict_logits(net, imgs), -1).numpy()
            tr = tf.cast(tf.squeeze(masks, -1), tf.int32).numpy()
            cm += confusion(tr, pr)
        iou, dice, rec, _, freq = all_class_metrics(cm)
        clin = float(np.mean(iou[1:]))
        clin3 = float(np.mean(iou[1:4]))
        fw = float(np.sum(freq * np.array(iou)))
        d = float(np.mean(dice[1:]))
        r = float(np.mean(rec[1:]))
        for k, v in zip(self.KEYS, [clin, clin3, fw, d, r]):
            self.hist[k].append(v)
        if logs is not None:
            logs.update(dict(zip(self.KEYS, [clin, clin3, fw, d, r])))
        print("  val ClinMIoU4=%.2f ClinMIoU3=%.2f FWIoU=%.2f | " % (clin * 100, clin3 * 100, fw * 100)
              + " ".join("%s=%.1f" % (CLASS_SHORT[c], iou[c] * 100) for c in range(NUM_CLASSES)))


class AlphaSchedule(keras.callbacks.Callback):
    # linear warm-up 0 -> alpha_peak over `ramp` epochs, then held (no release during training)
    def __init__(self, alpha_peak=0.5, warmup=0, ramp=2):
        super().__init__()
        self.peak, self.warmup, self.ramp = alpha_peak, warmup, ramp

    def value(self, e):
        if e < self.warmup:
            return 0.0
        if e < self.warmup + self.ramp:
            return self.peak * (e - self.warmup + 1) / self.ramp
        return self.peak

    def on_epoch_begin(self, epoch, logs=None):
        a = self.value(epoch)
        self.model.alpha.assign(np.float32(a))
        print("[alpha] ep %d = %.3f" % (epoch + 1, a))


class TimeGuard(keras.callbacks.Callback):
    def __init__(self, max_hours):
        super().__init__()
        self.deadline = time.time() + max_hours * 3600

    def on_epoch_end(self, epoch, logs=None):
        left = (self.deadline - time.time()) / 3600.0
        if left <= 0:
            print("[TimeGuard] time budget reached -> stop (best weights kept)")
            self.model.stop_training = True
        else:
            print("[TimeGuard] %.2fh left" % left)


class LrLog(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.lrs = []

    def on_epoch_end(self, epoch, logs=None):
        try:
            self.lrs.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))
        except Exception:
            self.lrs.append(float("nan"))


class EMAShadow(keras.callbacks.Callback):
    """Exponential moving average of every weight of the deployed model, updated once per optimiser step.

    It never touches gradients, data or random state.  Snapshots of the last `keep_last` epochs and of
    the raw-best epoch are held in memory; the epoch is chosen afterwards on validation FWIoU only.
    """

    def __init__(self, net, seg_metrics, decay=0.999, keep_last=8, accum_steps=1):
        super().__init__()
        self.net, self.metrics = net, seg_metrics
        self.decay, self.keep_last, self.accum = float(decay), int(keep_last), int(accum_steps)
        self.snaps, self._batches = {}, 0

    def on_train_begin(self, logs=None):
        self.vars = list(self.net.weights)
        self.t = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.shadow = [tf.Variable(tf.identity(tf.cast(v, tf.float32)), trainable=False) for v in self.vars]

        @tf.function
        def update():
            self.t.assign_add(1.0)
            d = tf.minimum(self.decay, (1.0 + self.t) / (10.0 + self.t))
            for s, v in zip(self.shadow, self.vars):
                s.assign(d * s + (1.0 - d) * tf.cast(v, tf.float32))

        self._update = update

    def on_train_batch_end(self, batch, logs=None):
        self._batches += 1
        if self._batches % self.accum == 0:
            self._update()

    def on_epoch_end(self, epoch, logs=None):
        self.snaps[epoch] = [s.numpy() for s in self.shadow]
        hist = self.metrics.hist["val_fwiou"]
        best = int(np.argmax(hist)) if hist else epoch
        for e in list(self.snaps):
            if e < epoch - self.keep_last + 1 and e != best:
                del self.snaps[e]
