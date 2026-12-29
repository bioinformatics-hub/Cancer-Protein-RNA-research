"""Fit on 265 CCLE lines, select the checkpoint on 30 and score on 74.
Use python prna.py train for the revised protocol. Record the layout with the state dict."""

import argparse
import json
import os
import pickle
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument(
    "--sctranslator_repo", default=os.path.join(HERE, "..", "external", "scTranslator")
)
ap.add_argument("--ckpt", default=os.path.join(HERE, "data", "scTranslator_10K.pt"))
ap.add_argument(
    "--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib")
)
ap.add_argument(
    "--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib")
)
ap.add_argument("--out", default=os.path.join(HERE, "results", "finetune_train_v2"))
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--target_stats",
    choices=["dev", "train"],
    default="train",
    help="lines whose per-protein mean and sd define the z-score: dev = all 295 development lines (what the paper runs used), train = the 265 training lines only, which keeps the 30 validation lines out of the target statistics. The 74 test lines are excluded either way.",
)
ap.add_argument(
    "--targets",
    choices=["zscore", "minmax"],
    default="zscore",
    help="zscore: per-protein z-score with training-line statistics; minmax: scTranslator's own scaling, min-max within each cell line (Eq. 1 of the paper)",
)
ap.add_argument(
    "--chunk_schedule",
    choices=["joint", "sequential"],
    default="joint",
    help="joint: each step uses all protein chunks of a batch; sequential: all batches on chunk 1, then chunk 2, ... (as in the January script)",
)
ap.add_argument(
    "--freeze_encoder",
    action="store_true",
    help="keep the pretrained encoder fixed; train only the translator and decoder",
)
ap.add_argument(
    "--max_steps",
    type=int,
    default=0,
    help="stop after this many optimiser steps (0 = no limit; for smoke tests)",
)
ap.add_argument(
    "--eval_lines",
    type=int,
    default=0,
    help="limit validation/test lines (0 = all; for smoke tests)",
)
args = ap.parse_args()
sys.path.insert(0, os.path.join(HERE, "src"))
import extval_core as xc

if os.path.exists(os.path.join(args.out, "best_state_dict.pt")):
    raise FileExistsError("Use a fresh --out directory")

sys.path.append(os.path.join(args.sctranslator_repo, "code", "model"))
from performer_enc_dec import scPerformerEncDec  # noqa: F401,E402  (needed to unpickle the checkpoint)

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
os.makedirs(args.out, exist_ok=True)
ENC, DEC = 20000, 1000

# ---------------- data ----------------
rna = joblib.load(args.rna)
prot = joblib.load(args.prot)
xc.check_ccle(rna, prot)
dic = os.path.join(args.sctranslator_repo, "code", "model", "ID_dic")
h2e = pickle.load(open(os.path.join(dic, "hgs_to_EntrezID.pkl"), "rb"))
e2m = pickle.load(open(os.path.join(dic, "EntrezID_to_myID.pkl"), "rb"))


def myid(s):
    e = h2e.get(s)
    m = e2m.get(e) if e else None
    return int(m) if m else None


genes = [g for g in rna.columns if myid(g) is not None]
gids = np.array([myid(g) for g in genes])
prots = [p for p in prot.columns if myid(p) is not None]
pids = np.array([myid(p) for p in prots])
print(
    f"genes {len(genes)}  proteins {len(prots)}  device {dev}"
    + (
        f" ({torch.cuda.get_device_name(0)})"
        if dev == "cuda"
        else "  <-- no GPU found: stop and check your environment"
    ),
    flush=True,
)

tr_all, te = xc.ccle_split(len(rna))
perm = np.random.default_rng(0).permutation(len(tr_all))
va = tr_all[perm[:30]]
tr = tr_all[perm[30:]]

X = rna[genes].values.astype(np.float32)
mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
Xn = ((X - mn) / np.where(mx > mn, mx - mn, 1) * (1 - 1e-8) + 1e-8).astype(
    np.float32
)  # scTranslator's input scaling
Y = prot[prots].values.astype(np.float32)
stat_rows = tr_all if args.target_stats == "dev" else tr
mu, sd = Y[stat_rows].mean(0), Y[stat_rows].std(0) + 1e-6
Yz = (Y - mu) / sd  # per-protein z-score
Ymm = (
    (Y - Y.min(1, keepdims=True))
    / np.where(
        Y.max(1, keepdims=True) > Y.min(1, keepdims=True),
        Y.max(1, keepdims=True) - Y.min(1, keepdims=True),
        1,
    )
    * (1 - 1e-8)
    + 1e-8
).astype(
    np.float32
)  # scTranslator's per-sample min-max (uses only that line's own values)
Ytrain = Ymm if args.targets == "minmax" else Yz  # what the loss is computed on

chunks = [np.arange(c, min(c + DEC, len(prots))) for c in range(0, len(prots), DEC)]


def batch_tensors(rows, ch):
    B = len(rows)
    x = np.zeros((B, ENC), np.float32)
    x[:, : len(genes)] = Xn[rows]
    gi = np.zeros((B, ENC), np.int64)
    gi[:, : len(genes)] = gids
    gm = np.zeros((B, ENC), bool)
    gm[:, : len(genes)] = True
    pi = np.zeros((B, DEC), np.int64)
    pi[:, : len(ch)] = pids[ch]
    pm = np.zeros((B, DEC), bool)
    pm[:, : len(ch)] = True
    t = lambda a: torch.from_numpy(a).to(dev)
    return t(x), t(gi), t(gm), t(pi), t(pm)


try:
    model = torch.load(
        args.ckpt, map_location=dev, weights_only=False
    )  # full pickled model (PyTorch >= 2.6 needs this)
except TypeError:
    model = torch.load(args.ckpt, map_location=dev)
model.train()
if args.freeze_encoder:
    for p_ in model.enc.parameters():
        p_.requires_grad_(False)
trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
print(f"targets: {args.targets}  chunk schedule: {args.chunk_schedule}", flush=True)
print(
    f"trainable weights: {sum(p_.numel() for p_ in trainable) / 1e6:.1f} M (encoder {'frozen' if args.freeze_encoder else 'trained'})",
    flush=True,
)
opt = torch.optim.Adam(trainable, lr=args.lr, amsgrad=True)


def encode_batch(rows):
    x, gi, gm, _, _ = batch_tensors(rows, chunks[0])
    with torch.set_grad_enabled(torch.is_grad_enabled() and not args.freeze_encoder):
        enc = model.enc(x, gi, return_encodings=True, mask=gm)
    return (
        model.translator(enc.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
    )


def decode_chunk(so, rows, ch):
    _, _, _, pi, pm = batch_tensors(rows, ch)
    # clone: the decoder adds the protein embedding to its input in place
    return model.dec(so.clone(), pi, mask=pm).reshape(len(rows), -1)[:, : len(ch)]


def predict(rows):
    model.eval()
    out = np.zeros((len(rows), len(prots)), np.float32)
    with torch.no_grad():
        for b in range(0, len(rows), args.batch):
            r = rows[b : b + args.batch]
            so = encode_batch(r)
            for ch in chunks:
                out[b : b + len(r), ch] = decode_chunk(so, r, ch).float().cpu().numpy()
    model.train()
    return out


def cell_r(a, b):
    """Pearson r across proteins within each cell line (the paper's per-cell metric, Eq. 6-7)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def cell_metrics(pred_z, rows):
    raw = (
        pred_z if args.targets == "minmax" else pred_z * sd + mu
    )  # z-scored predictions go back to the CCLE scale
    mp = np.broadcast_to(
        mu, raw.shape
    )  # same profile for every line: training mean per protein
    return {
        "cell_r_raw": cell_r(raw, Y[rows]),
        "cell_r_z": cell_r(pred_z, Yz[rows]),
        "cell_r_raw_mean_profile_baseline": cell_r(mp, Y[rows]),
    }


def protein_r_vs(pred, rows, T):
    a = pred - pred.mean(0)
    b = T[rows] - T[rows].mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def protein_r(pred, rows):
    return xc.pearson_cols(pred, Yz[rows])[0]


best, hist, t0, nstep = -np.inf, [], time.time(), 0
if args.eval_lines:
    va, te = va[: args.eval_lines], te[: args.eval_lines]
for ep in range(1, args.epochs + 1):
    losses = []
    if args.chunk_schedule == "joint":
        order = rng.permutation(tr)
        for b in range(0, len(order), args.batch):
            r = order[b : b + args.batch]
            opt.zero_grad()
            tot = 0.0
            so = encode_batch(r)
            cis = rng.permutation(len(chunks))
            for k, ci in enumerate(cis):  # same gradient as one MSE over all proteins
                ch = chunks[ci]
                y = decode_chunk(so, r, ch)
                loss = F.mse_loss(y, torch.from_numpy(Ytrain[r][:, ch]).to(dev)) * (
                    len(ch) / len(prots)
                )
                loss.backward(retain_graph=k < len(cis) - 1)
                tot += loss.item()
            opt.step()
            losses.append(tot)
            nstep += 1
            if args.max_steps and nstep >= args.max_steps:
                break
    else:  # January schedule: one chunk at a time, one step per batch per chunk
        for ch in chunks:
            order = rng.permutation(tr)
            for b in range(0, len(order), args.batch):
                r = order[b : b + args.batch]
                opt.zero_grad()
                y = decode_chunk(encode_batch(r), r, ch)
                loss = F.mse_loss(y, torch.from_numpy(Ytrain[r][:, ch]).to(dev))
                loss.backward()
                opt.step()
                losses.append(loss.item())
                nstep += 1
                if args.max_steps and nstep >= args.max_steps:
                    break
            if args.max_steps and nstep >= args.max_steps:
                break
    pv = predict(va)
    rv = float(np.nanmean(protein_r(pv, va)))
    cv = cell_metrics(pv, va)
    hist.append(
        {
            "epoch": ep,
            "train_loss": float(np.mean(losses)),
            "val_protein_r": rv,
            "val_cell_r_raw": float(np.nanmean(cv["cell_r_raw"])),
            "val_cell_r_z": float(np.nanmean(cv["cell_r_z"])),
        }
    )
    print(
        f"epoch {ep} loss {np.mean(losses):.3f} val protein-wise r {rv:.4f}  cell-wise r {np.nanmean(cv['cell_r_raw']):.4f} (z {np.nanmean(cv['cell_r_z']):.4f}) [{time.time() - t0:.0f}s]",
        flush=True,
    )
    json.dump(
        {"history": hist, "best_val_protein_r": max(best, rv)},
        open(os.path.join(args.out, "progress.json"), "w"),
        indent=2,
    )
    if rv > best:
        best = rv
        best_epoch = ep
        torch.save(model.state_dict(), os.path.join(args.out, "best_state_dict.pt"))

if not np.isfinite(best):
    raise ValueError("No valid validation PCC")
np.savez(
    os.path.join(args.out, "layout.npz"),
    rna_hash=xc.sha(args.rna),
    protein_hash=xc.sha(args.prot),
    genes=np.asarray(genes, str),
    gids=gids,
    proteins=np.asarray(prots, str),
    pids=pids,
    lines=np.asarray(rna.index, str),
    all_genes=np.asarray(rna.columns, str),
    all_proteins=np.asarray(prot.columns, str),
    train=tr,
    validation=va,
    test=te,
    mu=mu,
    sd=sd,
    targets=args.targets,
    target_stats=args.target_stats,
    checkpoint=xc.sha(os.path.join(args.out, "best_state_dict.pt")),
    base=xc.sha(args.ckpt),
)
model.load_state_dict(
    torch.load(os.path.join(args.out, "best_state_dict.pt"), map_location=dev)
)
pt = predict(te)
r = protein_r(pt, te)
cm = cell_metrics(pt, te)
np.savez(
    os.path.join(args.out, "test_predictions.npz"),
    pred=pt,
    r=r,
    mu=mu,
    sd=sd,
    target_stats=args.target_stats,
    targets=args.targets,
    proteins=np.array(prots, dtype=str),
    test_lines=np.array(rna.index[te], dtype=str),
    cell_r_raw=cm["cell_r_raw"],
    cell_r_z=cm["cell_r_z"],
)
m = {
    "best_epoch": best_epoch,
    "args": vars(args),
    "torch": str(torch.__version__),
    "numpy": np.__version__,
    "test_protein_r_mean": float(np.nanmean(r)),
    "test_protein_r_median": float(np.nanmedian(r)),
    "test_cell_r_raw_mean": float(np.nanmean(cm["cell_r_raw"])),
    "test_cell_r_raw_median": float(np.nanmedian(cm["cell_r_raw"])),
    "test_cell_r_z_mean": float(np.nanmean(cm["cell_r_z"])),
    "test_cell_r_raw_mean_profile_baseline": float(
        np.nanmean(cm["cell_r_raw_mean_profile_baseline"])
    ),
    "best_val_protein_r": best,
    "encoder": "frozen" if args.freeze_encoder else "trained",
    "targets": args.targets,
    "target_stats": args.target_stats,
    "n_target_stat_lines": int(len(stat_rows)),
    "chunk_schedule": args.chunk_schedule,
    "test_protein_r_vs_minmax_targets_mean": float(
        np.nanmean(protein_r_vs(pt, te, Ymm))
    ),
    "history": hist,
    "n_test": int(len(te)),
    "n_proteins": len(prots),
}
json.dump(m, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
print(
    f"TEST protein-wise r: mean {m['test_protein_r_mean']:.4f}, median {m['test_protein_r_median']:.4f}"
)
print(
    f"TEST cell-wise r:    mean {m['test_cell_r_raw_mean']:.4f} (z-scored targets {m['test_cell_r_z_mean']:.4f}); "
    f"same-profile-for-every-line baseline {m['test_cell_r_raw_mean_profile_baseline']:.4f}"
)
