"""Own-alignment of the ImageNet-21k ViT-S/16 to UNI2-h tokens of the BCSS TRAIN tiles (no labels).

  1. python -m pathomentor.align targets --data-root data/bcss_448 --out-dir teacher/align_448   (PyTorch, GPU)
  2. python -m pathomentor.align train   --data-root data/bcss_448 --targets teacher/align_448 --fov 448
  3. python -m pathomentor.train --model vit_s16 --init aligned --init-weights .../own_aligned_vits16_448.weights.h5 ...

Targets: PCA-256 of the 32x32 UNI2-h tokens (PCA fitted on train tiles), divided by one global RMS scale
taken from the train tiles. Student: ViT-S last tokens -> Dense 1024 + GELU -> Dense 256 -> 32x32.
Loss (1 - cosine) + smooth-L1, AdamW 2e-4 (2 warm-up epochs, cosine to 1e-6), weight decay 0.05, 60 epochs.
Val tiles only select the epoch; test tiles are never read. Repeat per FOV (448 and 256 in the paper).
"""
import argparse
import json
import math
import os
import time

import numpy as np

EPOCHS, LR, MIN_LR, WEIGHT_DECAY, WARMUP, BATCH = 60, 2e-4, 1e-6, 0.05, 2, 32
PCA_DIM, PCA_TILES, PCA_TOKENS = 256, 1500, 128


def build_targets(a):
    import torch

    from .data import list_pairs
    from .uni2h import GRID, UNI2_DIM, load_uni2h, make_dense_tokens, resolve_hf_token

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    um, prep, npref = load_uni2h(dev, resolve_hf_token(a.hf_token))
    tokens = make_dense_tokens(um, prep, npref, dev)
    os.makedirs(a.out_dir, exist_ok=True)
    train = list_pairs(os.path.join(a.data_root, "train"))[0]
    val = list_pairs(os.path.join(a.data_root, "val"))[0]

    rng = np.random.RandomState(0)
    by_inst = {}
    for p in train:
        by_inst.setdefault(os.path.basename(p)[5:7].upper(), []).append(p)
    per, pool = max(1, PCA_TILES // len(by_inst)), []
    for k in sorted(by_inst):
        files = list(by_inst[k])
        rng.shuffle(files)
        pool += files[:per]
    sample = []
    for i, p in enumerate(pool[:PCA_TILES]):
        flat = tokens(p).reshape(-1, UNI2_DIM)
        sample.append(flat[rng.choice(len(flat), PCA_TOKENS, replace=False)])
        if i % 200 == 0:
            print(f"PCA sample {i}/{min(len(pool), PCA_TILES)}")
    x = np.concatenate(sample).astype(np.float64)
    mu = x.mean(0)
    w, v = np.linalg.eigh(np.cov((x - mu).T))
    comps = v[:, np.argsort(w)[::-1][:PCA_DIM]].astype(np.float32)
    mu = mu.astype(np.float32)
    print("explained variance of PCA-%d: %.4f" % (PCA_DIM, np.sort(w)[::-1][:PCA_DIM].sum() / w.sum()))
    np.savez(os.path.join(a.out_dir, "pca256.npz"), mean=mu, components=comps)

    scale = None
    for split, paths in (("train", train), ("val", val)):
        out = np.lib.format.open_memmap(os.path.join(a.out_dir, f"targets_{split}.npy"), mode="w+",
                                        dtype=np.float16, shape=(len(paths), GRID, GRID, PCA_DIM))
        ss, t0 = 0.0, time.time()
        for i, p in enumerate(paths):
            z = (tokens(p).reshape(-1, UNI2_DIM) - mu) @ comps
            ss += float(np.square(z, dtype=np.float64).sum())
            out[i] = z.reshape(GRID, GRID, PCA_DIM)
            if i % 500 == 0:
                print(f"{split} {i}/{len(paths)}  {(time.time() - t0) / 60:.1f} min")
        if scale is None:
            scale = math.sqrt(ss / (len(paths) * GRID * GRID * PCA_DIM))     # train tiles only
        for i in range(0, len(paths), 256):
            out[i:i + 256] = out[i:i + 256].astype(np.float32) / scale
        out.flush()
        json.dump([os.path.basename(p) for p in paths], open(os.path.join(a.out_dir, f"index_{split}.json"), "w"))
    json.dump(dict(global_scale=scale), open(os.path.join(a.out_dir, "targets_meta.json"), "w"))
    print("targets ->", a.out_dir)


def train(a):
    from .determinism import enable_tf_determinism, seed_everything, set_deterministic_env

    set_deterministic_env()
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    from .data import build_eval, decode_u8, geo_apply, list_pairs, tf_photo
    from .models.layers import CaffeToHalfNorm, gelu
    from .models.pretrained import load_vit
    from .models.vit import DIM, PATCH, build_vit_encoder

    enable_tf_determinism()
    seed_everything(a.seed)
    size, grid = a.fov, a.fov // PATCH

    def targets(split, paths):
        names = json.load(open(os.path.join(a.targets, f"index_{split}.json")))
        row = {n: i for i, n in enumerate(names)}
        arr = np.load(os.path.join(a.targets, f"targets_{split}.npy"), mmap_mode="r")
        return arr, np.array([row[os.path.basename(p)] for p in paths], np.int64)

    imgs = list_pairs(os.path.join(a.data_root, "train"))[0]
    if a.max_train_tiles:
        imgs = imgs[: a.max_train_tiles]
    t_arr, t_rows = targets("train", imgs)
    v_paths = list_pairs(os.path.join(a.data_root, "val"))[0]
    v_arr, v_rows = targets("val", v_paths)
    tg, dim = t_arr.shape[1], t_arr.shape[-1]

    def fetch(r):
        return np.asarray(t_arr[r], np.float32)

    def one(path, r):
        pc = tf.random.uniform([], 0, 5, tf.int32)
        sd = tf.random.uniform([], 0, 2147483647, tf.int64)
        gc = tf.random.uniform([], 0, 3, tf.int32)
        img = tf.image.resize(tf.cast(tf_photo(decode_u8(path), pc, sd), tf.float32), [size, size])
        t = tf.numpy_function(fetch, [r], tf.float32)
        t.set_shape([tg, tg, dim])
        img = tf.keras.applications.resnet50.preprocess_input(geo_apply(gc, img))
        return img, geo_apply(gc, t)

    accum = max(1, a.batch // a.phys_batch)
    ds = tf.data.Dataset.from_tensor_slices((imgs, t_rows)).shuffle(len(imgs), seed=a.seed, reshuffle_each_iteration=True)
    ds = ds.map(one, num_parallel_calls=tf.data.AUTOTUNE).batch(a.phys_batch, drop_remainder=True)
    steps = (len(imgs) // a.phys_batch) // accum
    if steps < 1:
        raise SystemExit("not enough train tiles for one optimiser step")
    ds = ds.take(steps * accum).prefetch(tf.data.AUTOTUNE)
    val_ds = build_eval(os.path.join(a.data_root, "val"), size, a.phys_batch)

    encoder = build_vit_encoder(size)
    if a.init == "imagenet21k":
        load_vit(encoder, "imagenet21k", size)
    inp = keras.Input((size, size, 3))
    t = encoder(CaffeToHalfNorm(name="v33_caffe_to_halfnorm")(inp))[-1]
    t = layers.Reshape((grid, grid, DIM))(layers.Lambda(lambda z: z[:, 1:, :])(t))
    h = layers.Lambda(gelu)(layers.Dense(1024, name="v33_proj1")(t))
    h = layers.Dense(dim, name="v33_proj2")(h)
    net = keras.Model(inp, layers.Resizing(tg, tg, interpolation="bilinear")(h))

    total, warm = a.epochs * steps, min(WARMUP, a.epochs) * steps

    class WarmCos(keras.optimizers.schedules.LearningRateSchedule):
        def __call__(self, step):
            s = tf.cast(step, tf.float32)
            frac = tf.minimum(1.0, (s - warm) / max(1.0, float(total - warm)))
            cos = MIN_LR + 0.5 * (a.lr - MIN_LR) * (1.0 + tf.cos(math.pi * frac))
            return tf.where(s < warm, a.lr * (s + 1.0) / max(1.0, float(warm)), cos)

    opt = keras.optimizers.AdamW(WarmCos(), weight_decay=WEIGHT_DECAY)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "pos_embed", "cls_token", "norm"])
    opt.build(net.trainable_variables)
    acc = [tf.Variable(tf.zeros_like(v), trainable=False) for v in net.trainable_variables]

    @tf.function
    def micro(x, t):
        with tf.GradientTape() as tape:
            p = net(x, training=True)
            cos = tf.reduce_sum(tf.math.l2_normalize(p, -1) * tf.math.l2_normalize(t, -1), -1)
            d = tf.abs(p - t)
            sl1 = tf.reduce_mean(tf.where(d < 1.0, 0.5 * d * d, d - 0.5), -1)
            loss = tf.reduce_mean(1.0 - cos) + tf.reduce_mean(sl1)
            scaled = loss / accum
        for g_acc, g in zip(acc, tape.gradient(scaled, net.trainable_variables)):
            if g is not None:
                g_acc.assign_add(tf.convert_to_tensor(g))
        return loss

    @tf.function
    def apply():
        opt.apply_gradients(zip([tf.identity(g) for g in acc], net.trainable_variables))
        for g in acc:
            g.assign(tf.zeros_like(g))

    def val_cosine():
        total_, n, i = 0.0, 0, 0
        for x, _ in val_ds:
            p = net(x, training=False).numpy()
            tt = np.asarray(v_arr[v_rows[i:i + len(p)]], np.float32)
            i += len(p)
            c = (p * tt).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(tt, axis=-1) + 1e-8)
            total_ += float(c.reshape(len(p), -1).mean(1).sum())
            n += len(p)
        return total_ / n

    os.makedirs(a.out_dir, exist_ok=True)
    weights = os.path.join(a.out_dir, f"own_aligned_vits16_{size}.weights.h5")
    best, hist = -2.0, []
    for e in range(a.epochs):
        t0, loss, k = time.time(), 0.0, 0
        for x, t in ds:
            loss += float(micro(x, t))
            k += 1
            if k % accum == 0:
                apply()
        vc = val_cosine()
        hist.append(dict(epoch=e + 1, train_loss=loss / k, val_cos=vc, sec=round(time.time() - t0, 1)))
        if vc > best:
            best = vc
            encoder.save_weights(weights)
        print("epoch %2d | loss %.4f | val cosine %.4f (best %.4f) | %.0f s" % (e + 1, loss / k, vc, best, time.time() - t0))
        json.dump(hist, open(os.path.join(a.out_dir, f"align_history_{size}.json"), "w"), indent=1)
    print("aligned encoder ->", weights)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("targets", help="extract the PCA-256 UNI2-h token targets (PyTorch)")
    s.add_argument("--data-root", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--hf-token", default=None, help="default: env HF_TOKEN")
    s.add_argument("--device", default=None)
    s = sub.add_parser("train", help="align the ViT-S encoder (TensorFlow)")
    s.add_argument("--data-root", required=True)
    s.add_argument("--targets", required=True, help="output folder of the `targets` step")
    s.add_argument("--out-dir", default="teacher/aligned")
    s.add_argument("--fov", type=int, default=448)
    s.add_argument("--init", choices=["imagenet21k", "none"], default="imagenet21k", help="none = offline tests only")
    s.add_argument("--epochs", type=int, default=EPOCHS)
    s.add_argument("--lr", type=float, default=LR)
    s.add_argument("--batch", type=int, default=BATCH, help="effective batch")
    s.add_argument("--phys-batch", type=int, default=8, help="tiles per forward pass (gradients are accumulated)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-train-tiles", type=int, default=None)
    a = p.parse_args(argv)
    (build_targets if a.step == "targets" else train)(a)


if __name__ == "__main__":
    main()
