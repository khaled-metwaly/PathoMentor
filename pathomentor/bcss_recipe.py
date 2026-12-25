"""The FCN-8s baseline recipe used with BCSS (Amgad et al. 2019), retrained on the paper's split.

Reinhard colour normalisation per region of interest (target = mean of the training ROIs), random
crop of 96 % of the tile, brightness / contrast jitter drawn once per batch, batch 12 with the
gradient taken from its first 4 tiles (as in the released code), Adam 1e-5 (eps 1e-8) constant, and a
weighted cross-entropy averaged over all pixels with W_c = 1 - N_c / N.  Needs opencv-python.
"""
import json
import os
import re

import numpy as np
import tensorflow as tf
from PIL import Image

from . import NUM_CLASSES
from .data import _options, list_pairs, make_decode_mask
from .models.layers import CAFFE_MEAN

BIG_BATCH, GRAD_BATCH = 12, 4
FILE = "bcss_recipe.json"


def roi_of(path):
    return re.sub(r"_y\d+_x\d+(\.\w+)?$", "", os.path.basename(path))


def _lab(img):
    import cv2

    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB)


def roi_stats(paths):
    """Lab mean / std of the tissue pixels of every ROI (all of its tiles together)."""
    acc = {}
    for p in paths:
        img = np.array(Image.open(p).convert("RGB"))
        tissue = img.min(axis=2) < 220
        if tissue.sum() < 64:
            tissue = np.ones(tissue.shape, bool)
        v = _lab(img).astype(np.float64)[tissue]
        s = acc.setdefault(roi_of(p), [np.zeros(3), np.zeros(3), 0.0])
        s[0] += v.sum(0)
        s[1] += (v ** 2).sum(0)
        s[2] += len(v)
    return {k: (s1 / n, np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 1e-6))) for k, (s1, s2, n) in acc.items()}


def reinhard(img, mu, sd, tgt_mu, tgt_sd):
    import cv2

    lab = _lab(img).astype(np.float32)
    lab = (lab - mu.astype(np.float32)) * (tgt_sd / np.maximum(sd, 1e-3)).astype(np.float32) + tgt_mu.astype(np.float32)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


class BCSSRecipe:
    def __init__(self, cfg=None, target=None):
        self.cfg = cfg
        self.stats = {}
        if target is None:
            imgs, masks = list_pairs(cfg.train_dir)
            st = roi_stats(imgs)
            target = (np.mean([v[0] for v in st.values()], 0), np.mean([v[1] for v in st.values()], 0))
            self.stats.update(st)
            counts = np.zeros(NUM_CLASSES)
            for m in masks:
                a = np.array(Image.open(m)).ravel()
                counts += np.bincount(np.where(a > 4, 0, a), minlength=NUM_CLASSES)[:NUM_CLASSES]
            self.weights = np.array([0.0] + list(1.0 - counts[1:] / counts.sum()), np.float32)
            out = os.path.join(cfg.out_dir, cfg.tag)
            os.makedirs(out, exist_ok=True)
            json.dump(dict(target_mean_lab=target[0].tolist(), target_sd_lab=target[1].tolist(),
                           class_weights=self.weights.tolist()), open(os.path.join(out, FILE), "w"), indent=1)
        self.tgt_mu, self.tgt_sd = (np.asarray(t, np.float64) for t in target)

    @classmethod
    def from_run(cls, run_dir):
        path = os.path.join(run_dir, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} (normalisation target of the BCSS recipe) not found next to the weights")
        j = json.load(open(path))
        return cls(target=(j["target_mean_lab"], j["target_sd_lab"]))

    def loss(self):
        cw = tf.constant(self.weights, tf.float32)

        def seg_loss(y_true, logits):
            y = tf.cast(tf.squeeze(y_true, -1), tf.int32)
            oh = tf.one_hot(y, NUM_CLASSES, dtype=tf.float32)
            p = tf.nn.softmax(tf.cast(logits, tf.float32), -1) + 1e-4
            return tf.reduce_mean(-tf.reduce_sum(oh * tf.math.log(p) * cw, axis=-1))

        return seg_loss

    def _normalise(self, path):
        path = path.decode() if isinstance(path, bytes) else str(path)
        key = roi_of(path)
        if key not in self.stats:       # an ROI outside the indexed split: use this tile's own statistics
            self.stats.update(roi_stats([path]))
        return reinhard(np.array(Image.open(path).convert("RGB")), *self.stats[key], self.tgt_mu, self.tgt_sd)

    def decode_image(self, image_size):
        def decode(path):
            x = tf.numpy_function(self._normalise, [path], tf.uint8)
            x.set_shape([None, None, 3])
            x = tf.image.resize(tf.cast(x, tf.float32), [image_size, image_size])
            return x[..., ::-1] - CAFFE_MEAN

        return decode

    def build_eval(self, split_dir, image_size, batch_size, with_paths=False):
        imgs, masks = list_pairs(split_dir)
        self.stats.update(roi_stats(imgs))
        dimg, dmsk = self.decode_image(image_size), make_decode_mask(image_size)
        ds = tf.data.Dataset.from_tensor_slices((imgs, masks)).map(lambda a, b: (dimg(a), dmsk(b)),
                                                                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE).with_options(_options())
        return (ds, imgs) if with_paths else ds

    def build_train(self, seed):
        cfg = self.cfg
        imgs, masks = list_pairs(cfg.train_dir)
        if cfg.max_train_tiles:
            imgs, masks = imgs[: cfg.max_train_tiles], masks[: cfg.max_train_tiles]
        n, size = len(imgs), cfg.fov
        crop = max(16, int(round(size * 768 / 800 / 16)) * 16)      # 432 of 448, 240 of 256
        dmsk = make_decode_mask(size)

        def one(ip, mp):
            x = tf.numpy_function(self._normalise, [ip], tf.uint8)
            x.set_shape([None, None, 3])
            x = tf.image.resize(tf.cast(x, tf.float32), [size, size])
            both = tf.concat([x, tf.cast(dmsk(mp), tf.float32)], -1)
            both = tf.image.random_crop(both, [crop, crop, 4])
            return both[..., :3], tf.cast(both[..., 3:], tf.int32)

        def batch(x, y):
            x, y = x[:GRAD_BATCH], y[:GRAD_BATCH]
            x = tf.image.random_contrast(tf.image.random_brightness(x, 63.0), 0.2, 1.8)
            return x[..., ::-1] - CAFFE_MEAN, y

        ds = tf.data.Dataset.from_tensor_slices((imgs, masks)).shuffle(n, seed=seed, reshuffle_each_iteration=True)
        big = min(BIG_BATCH, n)
        ds = ds.batch(big, drop_remainder=True).unbatch().map(one, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(big).map(batch).prefetch(tf.data.AUTOTUNE).with_options(_options())
        return ds, n
