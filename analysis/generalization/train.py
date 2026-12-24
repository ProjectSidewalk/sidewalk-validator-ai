"""Fast fold trainer for the unseen-city study: one validator per (arm, label type, fold, seed), or one joint model.

Same recipe as round 3 where it matters (DINOv2-L, lr 1e-5, batch 32, RandomResizedCrop 0.7-1, flip, linear warmup and
decay), but with crops packed as 288 px arrays, bf16, and a short fixed schedule with the last epoch kept.

    python train.py --work $W --arm base --type CurbRamp --split city --fold 2 --seed 42

``--split city``: rows of the fold's cities are never trained on (unseen). ``--split pano``: rows of the fold's panorama
groups are never trained on, but their cities are (familiar). ``--split final``: train on every development city and score
the sealed cities; refused unless ``--unseal`` is the sha256 of the locked pre-registration (a copy sits beside this script on the cluster). A tenth of the training groups is
always kept out (``val``) for calibration. Gold-set rows are never trained on.
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

TYPES = ["CurbRamp", "NoCurbRamp", "Obstacle", "SurfaceProblem", "Crosswalk"]
BACKBONE = {"dinov2": ("facebook/dinov2-large", "main"),  # (repo, revision); DINOv3 at the commit backbones.py pins
            "dinov3": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51")}


class Net(nn.Module):
    """Backbone, ``[CLS, mean patch]`` pooling (as Dinov2ForImageClassification), one logit of ``incorrect`` per type."""
    def __init__(self, key, n_out):
        super().__init__()
        from transformers import AutoModel
        self.body = AutoModel.from_pretrained(BACKBONE[key][0], revision=BACKBONE[key][1])
        self.skip = 1 + getattr(self.body.config, "num_register_tokens", 0)
        self.head = nn.Linear(2 * self.body.config.hidden_size, n_out)
        nn.init.normal_(self.head.weight, std=0.02); nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.body(pixel_values=x).last_hidden_state
        return self.head(torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1))


def anchor_targets(tr):
    """Soft P(incorrect) and weight per training row, anchored on expert votes in the training rows only.

    An expert's vote decides the row (weight 2). A row only the crowd voted on gets the expert-confirmed rate of rows
    with the same type, class and first tag, shrunk with 20 pseudo-rows toward the type and class rate
    (itself shrunk with 5 toward the crowd's verdict)."""
    crowd = np.where(tr.cd - tr.ca > 1, 1, np.where(tr.ca - tr.cd > 2, 0, -1))
    e = tr.e.to_numpy(); tag = tr.tags.fillna("[]").map(lambda s: (json.loads(s) or ["none"])[0])
    k = pd.DataFrame({"t": tr.label_type.to_numpy(), "c": tr.y.to_numpy(), "tag": tag.to_numpy(), "crowd": crowd, "e": e})
    r = k[(k.crowd >= 0) & k.e.notna()].assign(c=lambda d: d.crowd)
    top = r.groupby(["t", "c"]).e.agg(["sum", "size"]); cell = r.groupby(["t", "c", "tag"]).e.agg(["sum", "size"])
    y = np.empty(len(k)); w = np.ones(len(k))
    for i, (t, c, g, ei) in enumerate(zip(k.t, k.c, k.tag, k.e)):
        if ei == ei:
            y[i], w[i] = ei, 2.0
            continue
        s, n = top.loc[(t, c)] if (t, c) in top.index else (0, 0)
        base = (s + c * 5) / (n + 5)
        s, n = cell.loc[(t, c, g)] if (t, c, g) in cell.index else (0, 0)
        y[i] = (s + 20 * base) / (n + 20)
    return y, w


def balance_weights(tr):
    """City weight ~ sqrt(rows), and the two classes equal within a city (ratio capped at 10), per type."""
    n = tr.groupby(["label_type", "city"]).y.transform("size"); nc = tr.groupby(["label_type", "city", "y"]).y.transform("size")
    w = np.minimum(n / (2 * nc), 10) / np.sqrt(n)
    return (w / w.groupby(tr.label_type).transform("mean")).to_numpy()


def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--work", required=True); a("--arm", default="base"); a("--type", required=True); a("--split", choices=["city", "pano", "final"], required=True)
    a("--fold", type=int, default=0); a("--seed", type=int, default=42); a("--epochs", type=int, default=6); a("--lr", type=float, default=1e-5)
    a("--unseal"); a("--out"); o = p.parse_args(); t0 = time.time()
    parts = set(o.arm.split("+")); key = "dinov3" if "dinov3" in parts else "dinov2"
    assert parts <= {"base", "bal", "anchor", "dinov3", "joint"}, parts
    assert (o.split == "final") == bool(o.unseal), "the sealed cities need --unseal, and only --split final reads them"
    if o.unseal:  # the locked pre-registration beside this file, which names the only arms that may be read
        import hashlib, re
        b = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prereg.md"), "rb").read(); m = re.search(r"^FROZEN ARMS: (.+)$", b.decode(), re.M)
        assert m and o.arm in m[1].split(", "), "the pre-registration does not name this arm"
        assert hashlib.sha256(b).hexdigest() == o.unseal, "--unseal must be the sha256 of the committed pre-registration"; print("prereg", o.unseal)
    out = o.out or f"{o.work}/runs/{o.arm}.{o.type}.{o.split}{o.fold}.s{o.seed}.csv"
    if os.path.exists(out):
        return print("done already", out)
    torch.manual_seed(o.seed); np.random.seed(o.seed); torch.backends.cuda.matmul.allow_tf32 = True
    types = TYPES if "joint" in parts else [o.type]
    d = pd.read_csv(f"{o.work}/folds.csv"); d = d[d.label_type.isin(types)]
    if o.split != "final":
        d = d[~d.sealed]
    imgs, frames = [], []
    for t in types:
        u = pd.read_csv(f"{o.work}/pack/{t}.uids.csv").reset_index(names="i"); x = d[d.label_type == t].merge(u, on="label_uid", validate="one_to_one").sort_values("i")
        imgs.append(torch.from_numpy(np.load(f"{o.work}/pack/{t}.npy", mmap_mode="r")[x.i.to_numpy()])); frames.append(x)
    d = pd.concat(frames, ignore_index=True); X = torch.cat(imgs); assert len(X) == len(d)
    held = d.sealed if o.split == "final" else d.cfold == o.fold if o.split == "city" else d.pfold == o.fold
    val = ~held & (np.random.default_rng(99).permutation(d.grp.max() + 1)[d.grp] % 10 == 0)
    tr = np.flatnonzero(~held & ~val & ~d.gold)
    T = d.iloc[tr]; y, w = T.y.to_numpy(float), np.ones(len(T))
    if "anchor" in parts: y, w = anchor_targets(T)
    prob = balance_weights(T) if "bal" in parts else None
    ti = torch.tensor([types.index(t) for t in d.label_type]).cuda()
    Y = torch.zeros(len(d)); Y[tr] = torch.tensor(y, dtype=torch.float); Y = Y.cuda()
    V = torch.zeros(len(d)); V[tr] = torch.tensor(w, dtype=torch.float); V = V.cuda()
    net = Net(key, len(types)).cuda(); mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).cuda()
    dec = [q for q in net.parameters()]; opt = torch.optim.AdamW(dec, lr=o.lr, weight_decay=0.0, fused=True)
    B = 32; steps = o.epochs * (len(tr) // B); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0, (steps - s) / (0.9 * steps))))
    rng = np.random.default_rng(o.seed); order = []
    for _ in range(o.epochs):
        order.append(rng.permutation(tr) if prob is None else rng.choice(tr, len(tr), p=prob / prob.sum()))
    net.train(); run = 0.0
    for s in range(steps):
        e, b = divmod(s, len(tr) // B); ix = order[e][b * B:(b + 1) * B]
        x = X[ix].cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
        # one RandomResizedCrop(224, scale 0.7-1, ratio 3/4-4/3) and one flip per image, as an affine grid
        area = torch.empty(B).uniform_(0.7, 1); ra = torch.exp(torch.empty(B).uniform_(-0.2877, 0.2877))
        cw = torch.sqrt(area * ra).clamp(max=1); ch = torch.sqrt(area / ra).clamp(max=1)
        cx = (torch.rand(B) * 2 - 1) * (1 - cw); cy = (torch.rand(B) * 2 - 1) * (1 - ch); fl = torch.where(torch.rand(B) < .5, -1., 1.)
        th = torch.zeros(B, 2, 3); th[:, 0, 0] = cw * fl; th[:, 0, 2] = cx; th[:, 1, 1] = ch; th[:, 1, 2] = cy
        x = F.grid_sample(x, F.affine_grid(th.cuda(), (B, 3, 224, 224), align_corners=False), mode="bilinear", align_corners=False)
        j = torch.from_numpy(ix).cuda()
        with torch.autocast("cuda", torch.bfloat16):
            z = net((x - mean) / std)
        z = z.float().gather(1, ti[j, None])[:, 0]
        loss = (F.binary_cross_entropy_with_logits(z, Y[j], reduction="none") * V[j]).sum() / V[j].sum()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(dec, 1.0); opt.step(); sched.step(); run = .98 * run + .02 * loss.item()
        if s % 200 == 0: print(s, steps, round(run, 4), round(time.time() - t0), flush=True)
    net.eval(); ev = np.flatnonzero(held | val); Z = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(ev), 128):
            j = ev[i:i + 128]; x = X[j].cuda().permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, 256, mode="bilinear", antialias=True, align_corners=False)[:, :, 16:240, 16:240]
            Z.append(net((x - mean) / std).float().gather(1, ti[torch.from_numpy(j).cuda(), None])[:, 0].cpu())
    r = d.iloc[ev][["label_uid", "label_type"]].assign(part=np.where(held.iloc[ev], "held", "val"), z=torch.cat(Z).numpy())
    r.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    h = d.iloc[ev].assign(z=r.z.to_numpy(), part=r.part.to_numpy())
    from sklearn.metrics import roc_auc_score
    print("AUC", o.arm, o.type, o.split, o.fold, {k: (len(g), round(roc_auc_score(g.y, g.z), 3)) for k, g in h.groupby(["label_type", "part"]) if g.y.nunique() > 1} if o.split != "final" else "sealed, not printed", "sec", round(time.time() - t0), "train", len(tr), flush=True)


if __name__ == "__main__":
    main()
