import glob
import json
import os
import re

import numpy as np
import tensorflow as tf

from . import NUM_CLASSES
from .augment import photo_aug  # noqa: F401

def tf_photo(img_u8, code, seed):
    out = tf.numpy_function(photo_aug, [img_u8, code, seed], tf.uint8)
    out.set_shape([None, None, 3])
    return out


def geo_apply(geo, t):
    t = tf.cond(tf.equal(geo, 1), lambda: tf.image.flip_left_right(t), lambda: t)
    t = tf.cond(tf.equal(geo, 2), lambda: tf.image.rot90(t, 1), lambda: t)
    return t


def decode_u8(path):
    x = tf.io.read_file(path)
    x = tf.image.decode_png(x, channels=3)
    x.set_shape([None, None, 3])
    return x


def make_decode_mask(image_size):
    def decode_mask(path):
        m = tf.io.read_file(path)
        m = tf.image.decode_png(m, channels=1)
        m.set_shape([None, None, 1])
        m = tf.image.resize(m, [image_size, image_size], method="nearest")
        m = tf.cast(m, tf.int32)
        return tf.where(m > 4, tf.zeros_like(m), m)   # stray labels > 4 -> ignore (0)
    return decode_mask


def make_decode_image_clean(image_size):
    def decode_image_clean(path):
        x = decode_u8(path)
        x = tf.image.resize(tf.cast(x, tf.float32), [image_size, image_size])
        return tf.keras.applications.resnet50.preprocess_input(x)
    return decode_image_clean


# ---------------------------------------------------------------------------
# File indexing
# ---------------------------------------------------------------------------
def list_pairs(split_dir):
    imgs = sorted(glob.glob(os.path.join(split_dir, "image", "*.png")))
    masks = [os.path.join(split_dir, "mask", os.path.basename(p)) for p in imgs]
    missing = [m for m in masks if not os.path.isfile(m)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} masks missing in {split_dir}/mask (e.g. {missing[0]})")
    if not imgs:
        raise FileNotFoundError(f"no PNG tiles in {split_dir}/image")
    return imgs, masks


def patient_of(path, regex):
    m = re.search(regex, os.path.basename(path), re.I)
    return m.group(1).upper() if m else os.path.splitext(os.path.basename(path))[0]


class TeacherCache:
    # memory-mapped 32x32x5 soft class-maps, one row per TRAIN tile (by basename)
    def __init__(self, npy_path, index_path, teach_grid=32):
        self.arr = np.load(npy_path, mmap_mode="r")
        names = json.load(open(index_path))
        self.row = {b: i for i, b in enumerate(names)}
        if tuple(self.arr.shape[1:]) != (teach_grid, teach_grid, NUM_CLASSES):
            raise ValueError(f"teacher cache shape {self.arr.shape} != (N,{teach_grid},{teach_grid},{NUM_CLASSES})")

    def rows_for(self, img_paths):
        miss = [os.path.basename(p) for p in img_paths if os.path.basename(p) not in self.row]
        if miss:
            raise ValueError(f"{len(miss)} train tiles missing from teacher cache (e.g. {miss[0]}); rebuild the cache on this split")
        return np.array([self.row[os.path.basename(p)] for p in img_paths], np.int32)

    def fetch(self, r):
        return np.asarray(self.arr[int(r)], np.float32)


# ---------------------------------------------------------------------------
# tf.data builders
# ---------------------------------------------------------------------------
def _options():
    opt = tf.data.Options()
    opt.experimental_deterministic = True
    return opt


def build_train(cfg, seed, teacher=None):
    imgs, masks = list_pairs(cfg.train_dir)
    if cfg.max_train_tiles:
        imgs, masks = imgs[: cfg.max_train_tiles], masks[: cfg.max_train_tiles]
    n = len(imgs)
    size = cfg.fov
    decode_mask = make_decode_mask(size)
    augment = cfg.augment

    def draw():
        if augment:
            pc = tf.random.uniform([], 0, 5, tf.int32)
            sd = tf.random.uniform([], 0, 2147483647, tf.int64)
            gc = tf.random.uniform([], 0, 3, tf.int32)
        else:
            pc = tf.constant(0, tf.int32)
            sd = tf.constant(0, tf.int64)
            gc = tf.constant(0, tf.int32)
        return pc, sd, gc

    if teacher is not None:
        rows = teacher.rows_for(imgs)
        ds = tf.data.Dataset.from_tensor_slices((imgs, masks, rows)).shuffle(n, seed=seed, reshuffle_each_iteration=True)
        tg = cfg.teach_grid

        def _m(ip, mp, tr):
            pc, sd, gc = draw()
            img = tf_photo(decode_u8(ip), pc, sd)
            img = tf.image.resize(tf.cast(img, tf.float32), [size, size])
            msk = decode_mask(mp)
            tsoft = tf.numpy_function(teacher.fetch, [tr], tf.float32)
            tsoft.set_shape([tg, tg, NUM_CLASSES])
            img = geo_apply(gc, img)
            msk = geo_apply(gc, msk)
            tsoft = geo_apply(gc, tsoft)
            img = tf.keras.applications.resnet50.preprocess_input(img)
            return img, (msk, tsoft)
    else:
        ds = tf.data.Dataset.from_tensor_slices((imgs, masks)).shuffle(n, seed=seed, reshuffle_each_iteration=True)

        def _m(ip, mp):
            pc, sd, gc = draw()
            img = tf_photo(decode_u8(ip), pc, sd)
            img = tf.image.resize(tf.cast(img, tf.float32), [size, size])
            msk = decode_mask(mp)
            img = geo_apply(gc, img)
            msk = geo_apply(gc, msk)
            img = tf.keras.applications.resnet50.preprocess_input(img)
            return img, msk

    ds = ds.map(_m, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.phys_batch, drop_remainder=True).prefetch(tf.data.AUTOTUNE).with_options(_options())
    return ds, n


def build_eval(split_dir, image_size, batch_size, with_paths=False):
    imgs, masks = list_pairs(split_dir)
    dimg = make_decode_image_clean(image_size)
    dmsk = make_decode_mask(image_size)
    ds = tf.data.Dataset.from_tensor_slices((imgs, masks)).map(lambda a, b: (dimg(a), dmsk(b)),
                                                                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE).with_options(_options())
    return (ds, imgs) if with_paths else ds
