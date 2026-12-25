"""UNI2-h reference models of the paper (PyTorch): upper references, not students.

  --mode frozen   frozen UNI2-h tokens -> segmentation decoder + ResNet-50 stride-4 detail path
  --mode lora     the same with LoRA (r 16, alpha 16) on every attention qkv projection of UNI2-h

Decoder: LayerNorm -> 1x1 -> ASPP(1,2,3) -> stride 4, concatenated with a 48-channel ResNet-50 detail
path, two 3x3 blocks, classifier, bilinear x4. Loss, augmentation, split and metrics as for the students.
The paper's LoRA reference was trained with PyTorch on two GPUs; its frozen reference was trained in
TensorFlow from cached tokens. This single-GPU script reproduces the design, not the exact numbers.

  python references/uni2h_reference.py --mode lora --data-root data/bcss_448 --fov 448 --seed 0 --hf-token ...
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathomentor.augment import geo_numpy, photo_aug  # noqa: E402
from pathomentor.metrics import all_class_metrics, confusion  # noqa: E402
from pathomentor.report import print_summary, summarise, write_per_patient_csv  # noqa: E402
from pathomentor.uni2h import load_uni2h, resolve_hf_token  # noqa: E402

NC, IGNORE = 5, 0
CLASS_WEIGHTS = [0.0, 0.636, 0.674, 1.229, 1.461]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


class Tiles(torch.utils.data.Dataset):
    def __init__(self, split_dir, size, seed=0, train=False, limit=None):
        d = os.path.join(split_dir, "image")
        self.names = sorted(f for f in os.listdir(d) if f.endswith(".png"))[:limit]
        self.dir, self.size, self.seed, self.train, self.epoch = split_dir, size, seed, train, 0

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        x = np.array(Image.open(os.path.join(self.dir, "image", n)).convert("RGB").resize((self.size,) * 2, Image.BILINEAR))
        y = np.array(Image.open(os.path.join(self.dir, "mask", n)).resize((self.size,) * 2, Image.NEAREST))
        if self.train:
            rs = np.random.RandomState((self.seed * 1000003 + self.epoch * 100003 + i) & 0x7FFFFFFF)
            g, c, s = rs.randint(0, 3), rs.randint(0, 5), rs.randint(0, 2147483647)
            x, y = geo_numpy(photo_aug(x, c, s), g), geo_numpy(y, g)
        y = np.where(y > 4, 0, y).astype(np.int64)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float(), torch.from_numpy(y.copy())


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=1, d=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ASPP(nn.Module):
    def __init__(self, cin, c=256, rates=(1, 2, 3)):
        super().__init__()
        self.c1 = ConvBlock(cin, c)
        self.cr = nn.ModuleList([ConvBlock(cin, c, 3, r) for r in rates])
        self.pc = ConvBlock(cin, c)
        self.fuse = ConvBlock(c * (2 + len(rates)), c)

    def forward(self, x):
        p = F.interpolate(self.pc(F.adaptive_avg_pool2d(x, 1)), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([self.c1(x)] + [c(x) for c in self.cr] + [p], 1))


class Reference(nn.Module):
    def __init__(self, fm, npref, size, lora, checkpoint=True):
        super().__init__()
        import torchvision

        self.fm, self.npref, self.size, self.checkpoint = fm, npref, size, checkpoint and lora
        for p in fm.parameters():
            p.requires_grad = False
        if lora:
            for blk in fm.blocks:
                blk.attn.qkv = LoRA(blk.attn.qkv)
        d = fm.embed_dim
        self.tok = 224 // fm.patch_embed.patch_size[0]
        self.ln = nn.LayerNorm(d, eps=1e-6)
        self.proj, self.aspp = ConvBlock(d, 256), ASPP(256)
        r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1a, self.l1b, b3 = r.layer1[0], r.layer1[1], r.layer1[2]
        self.l1c = nn.ModuleList([b3.conv1, b3.bn1, b3.conv2, b3.bn2])     # stride-4, 64-channel detail tap
        self.low = ConvBlock(64, 48)
        self.dec1, self.dec2 = ConvBlock(256 + 48, 256, 3), ConvBlock(256, 256, 3)
        self.cls = nn.Conv2d(256, NC, 1)

    def tokens(self, x):
        b = x.shape[0]
        if x.shape[-1] != 448:
            x = F.interpolate(x, size=(448, 448), mode="bicubic", align_corners=False)
        w = x.reshape(b, 3, 2, 224, 2, 224).permute(0, 2, 4, 1, 3, 5).reshape(b * 4, 3, 224, 224)
        fm = self.fm
        h = fm.norm_pre(fm.patch_drop(fm._pos_embed(fm.patch_embed(w))))
        for blk in fm.blocks:
            h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False) if (self.training and self.checkpoint) else blk(h)
        f = fm.norm(h)[:, self.npref:, :]
        t = self.tok
        return f.reshape(b, 2, 2, t, t, -1).permute(0, 5, 1, 3, 2, 4).reshape(b, f.shape[-1], 2 * t, 2 * t)

    def forward(self, x255):
        x = (x255 - MEAN.to(x255.device)) / STD.to(x255.device)
        t = self.ln(self.tokens(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        t = F.interpolate(self.aspp(self.proj(t)), size=(self.size // 4,) * 2, mode="bilinear", align_corners=False)
        h = self.l1b(self.l1a(self.stem(x)))
        c1, b1, c2, b2 = self.l1c
        h = F.relu(b2(c2(F.relu(b1(c1(h))))))
        z = self.dec2(self.dec1(torch.cat([t, self.low(h)], 1)))
        return F.interpolate(self.cls(z), scale_factor=4, mode="bilinear", align_corners=False)


def seg_loss(logits, y, cw):
    valid = (y != IGNORE).float()
    logp = F.log_softmax(logits, 1)
    pw = cw[y] * valid
    wce = (-logp.gather(1, y[:, None])[:, 0] * pw).sum() / (pw.sum() + 1e-6)
    pr = logp.exp() * valid[:, None]
    oh = F.one_hot(y, NC).permute(0, 3, 1, 2).float() * valid[:, None]
    dice = 2.0 * (oh * pr).sum((2, 3)) / ((oh + pr).sum((2, 3)) + 1e-6)
    return 0.6 * wce + 0.4 * (1.0 - dice[:, 1:]).mean()


@torch.no_grad()
def confusions(net, loader, dev, amp):
    net.eval()
    out = []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            pr = net(x.to(dev)).float().argmax(1).cpu().numpy()
        out += [confusion(y[j].numpy(), pr[j]) for j in range(len(pr))]
    return out


def val_fwiou(cms):
    iou, _, _, _, freq = all_class_metrics(sum(cms))
    return float(np.sum(freq * np.array(iou)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["frozen", "lora"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--fov", type=int, default=448)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--hf-token", default=None, help="default: env HF_TOKEN")
    p.add_argument("--class-weights", default=None, help="class_weights.json (default: <data-root>/class_weights.json)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--eff-batch", type=int, default=32)
    p.add_argument("--phys-batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-train-tiles", type=int, default=None)
    a = p.parse_args(argv)

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    cw_path = a.class_weights or os.path.join(a.data_root, "class_weights.json")
    weights = CLASS_WEIGHTS
    if os.path.isfile(cw_path):
        weights = json.load(open(cw_path))["weights"]
    cw = torch.tensor(weights, dtype=torch.float32, device=dev)
    cw[0] = 0

    split = lambda s: os.path.join(a.data_root, s)  # noqa: E731
    train = Tiles(split("train"), a.fov, a.seed, train=True, limit=a.max_train_tiles)
    loader = lambda ds, **kw: torch.utils.data.DataLoader(ds, batch_size=a.phys_batch, num_workers=a.workers, **kw)  # noqa: E731
    val = loader(Tiles(split("val"), a.fov))
    fm, _, npref = load_uni2h(dev, resolve_hf_token(a.hf_token))
    net = Reference(fm, npref, a.fov, a.mode == "lora").to(dev)
    params = [q for q in net.parameters() if q.requires_grad]
    print("trainable %.2f M" % (sum(q.numel() for q in params) / 1e6))
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.7, patience=3, min_lr=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tag = f"uni2h-{a.mode}_reference_fov{a.fov}_seed{a.seed}"
    out = os.path.join(a.out_dir, tag)
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, tag + "_trainable.pt")
    keep = [k for k in net.state_dict() if not k.startswith("fm.") or k.endswith((".qkv.A", ".qkv.B"))]
    accum = max(1, a.eff_batch // a.phys_batch)
    best, best_ep, bad, hist = -1.0, 0, 0, []
    for ep in range(a.epochs):
        train.epoch = ep
        net.train()
        total, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader(train, shuffle=True, drop_last=True,
                                          generator=torch.Generator().manual_seed(a.seed * 1000 + ep))):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = net(x.to(dev))
            loss = seg_loss(logits.float(), y.to(dev), cw)
            scaler.scale(loss / accum).backward()
            total, n = total + float(loss.detach()), n + 1
            if (i + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        v = val_fwiou(confusions(net, val, dev, amp))
        sched.step(v)
        hist.append(dict(epoch=ep + 1, val_fwiou=v, train_loss=total / max(n, 1)))
        print("epoch %d | loss %.4f | val FWIoU %.2f" % (ep + 1, total / max(n, 1), v * 100))
        if v > best:
            best, best_ep, bad = v, ep + 1, 0
            sd = net.state_dict()
            torch.save({k: sd[k].cpu() for k in keep}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                break

    net.load_state_dict(torch.load(ckpt, map_location=dev), strict=False)
    test = Tiles(split("test"), a.fov)
    cms = confusions(net, loader(test), dev, amp)
    per = {}
    for name, cm in zip(test.names, cms):
        pid = name[:12].upper() if name.upper().startswith("TCGA-") else os.path.splitext(name)[0]
        per[pid] = per.get(pid, 0) + cm
    res, pp = summarise(sum(cms), per)
    print_summary(tag, res)
    write_per_patient_csv(os.path.join(out, tag + "_per_patient.csv"), pp, "reference", a.fov, a.seed)
    json.dump(dict(student=f"uni2h-{a.mode}", arm="reference", fov=a.fov, seed=a.seed, val_best_epoch=best_ep,
                   val=dict(fwiou=best), history=hist, test=res), open(os.path.join(out, tag + "_results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
