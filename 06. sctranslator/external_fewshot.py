"""Group samples by verified patient IDs. Run python prna.py fewshot and python prna.py few-report.
Use the full budget and default schedule for the paper. Shortened runs are for tests only."""

import argparse
import os
import pickle
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import extval_core as xc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument(
    "--sctranslator_repo", default=os.path.join(HERE, "..", "external", "scTranslator")
)
ap.add_argument("--ckpt", default=os.path.join(HERE, "data", "scTranslator_10K.pt"))
ap.add_argument(
    "--state_dict",
    default=os.path.join(HERE, "results", "finetune_train_v2", "best_state_dict.pt"),
)
ap.add_argument(
    "--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib")
)
ap.add_argument(
    "--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib")
)
ap.add_argument("--valdata", default=os.path.join(HERE, "data", "val_data"))
ap.add_argument("--raw_dir", default=os.path.join(HERE, "data", "Collection_A"))
ap.add_argument("--variant", default="A", choices=["A", "B"])
ap.add_argument("--k", nargs="+", type=int, default=[10, 20])
ap.add_argument("--draws", type=int, default=3)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--eval_batch", type=int, default=8)
ap.add_argument("--platforms", nargs="+", default=["TMT", "iTRAQ", "LabelFree"])
ap.add_argument("--cohorts", nargs="*", default=None)
ap.add_argument(
    "--max_eval", type=int, default=0, help="limit held-out samples (smoke tests only)"
)
ap.add_argument(
    "--max_steps", type=int, default=0, help="limit optimiser steps (smoke tests only)"
)
ap.add_argument(
    "--freeze_encoder",
    action="store_true",
    help="train only the translator and decoder (default: whole model, as in the CCLE fine-tune)",
)
ap.add_argument("--out", default=None)
import joblib

ap.add_argument("--prepared")
ap.add_argument("--patients", required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
mapping = xc.patient_map(args.patients)
out_dir = args.out or os.path.join(HERE, "results", f"external_fewshot_{args.variant}")
os.makedirs(out_dir, exist_ok=True)

sys.path.append(os.path.join(args.sctranslator_repo, "code", "model"))
from performer_enc_dec import scPerformerEncDec  # noqa: F401,E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
ENC, DEC = 20000, 1000
rna, prot, tr_all, te, med = xc.load_ccle(args.rna, args.prot)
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
xc.validate_layout(args.state_dict, genes, gids, prots, pids, rna, prot, args.ckpt)
chunks = [np.arange(c, min(c + DEC, len(prots))) for c in range(0, len(prots), DEC)]
try:
    model = torch.load(args.ckpt, map_location=dev, weights_only=False)
except TypeError:
    model = torch.load(args.ckpt, map_location=dev)
sd0 = torch.load(args.state_dict, map_location="cpu")
print(f"model loaded on {dev}", flush=True)
T = lambda a: torch.from_numpy(a).to(dev)


def enc_batch(xb):
    B = len(xb)
    x = np.zeros((B, ENC), np.float32)
    x[:, : len(genes)] = xb
    gi = np.zeros((B, ENC), np.int64)
    gi[:, : len(genes)] = gids
    gm = np.zeros((B, ENC), bool)
    gm[:, : len(genes)] = True
    with torch.set_grad_enabled(torch.is_grad_enabled() and not args.freeze_encoder):
        e = model.enc(T(x), T(gi), return_encodings=True, mask=T(gm))
    return model.translator(e.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()


def dec_chunk(so, B, ch):
    pi = np.zeros((B, DEC), np.int64)
    pi[:, : len(ch)] = pids[ch]
    pm = np.zeros((B, DEC), bool)
    pm[:, : len(ch)] = True
    return model.dec(so.clone(), T(pi), mask=T(pm)).reshape(B, -1)[:, : len(ch)]


@torch.no_grad()
def predict(Xn):
    model.eval()
    out = np.zeros((len(Xn), len(prots)), np.float32)
    for b in range(0, len(Xn), args.eval_batch):
        xb = Xn[b : b + args.eval_batch]
        so = enc_batch(xb)
        for ch in chunks:
            out[b : b + len(xb), ch] = dec_chunk(so, len(xb), ch).float().cpu().numpy()
    return out


EXT = (
    joblib.load(args.prepared)
    if args.prepared
    else xc.load_external(args.valdata, args.raw_dir)
)
print("external cohorts loaded", flush=True)
prog_path = os.path.join(out_dir, "progress.csv")
import json, random

record = dict(
    args=vars(args),
    checkpoint=xc.sha(args.state_dict),
    patients=xc.sha(args.patients),
    torch=str(torch.__version__),
    numpy=np.__version__,
    prepared=xc.sha(args.prepared) if args.prepared else None,
)
config_path = os.path.join(out_dir, "config.json")
if os.path.exists(config_path):
    with open(config_path) as f:
        if json.load(f) != record:
            raise ValueError("Few-shot configuration changed. Use a fresh directory")
elif os.listdir(out_dir):
    raise ValueError("Use a fresh directory")
else:
    with open(config_path, "w") as f:
        json.dump(record, f, indent=2)
done = set(pd.read_csv(prog_path).run) if os.path.exists(prog_path) else set()
for plat in args.platforms:
    d = EXT[plat]
    Xall, _ = xc.model_inputs(d["rna"], d["cohort"], rna.columns, med, args.variant)
    Xall = xc.minmax_rows(Xall[:, rna.columns.get_indexer(genes)])
    common = [p for p in prots if p in d["prot"].columns]
    pcol = np.array([prots.index(p) for p in common])
    Yall = np.full((len(Xall), len(prots)), np.nan, np.float32)
    Yall[:, pcol] = d["prot"][common].to_numpy(np.float32)
    for c in pd.unique(d["cohort"]):
        if args.cohorts and c not in args.cohorts:
            continue
        rows = np.flatnonzero(d["cohort"] == c)
        for k in args.k:
            for draw in range(args.draws):
                run = f"{c}_k{k}_d{draw}"
                if run in done and os.path.exists(os.path.join(out_dir, run + ".npz")):
                    continue
                t0 = time.time()
                seed = zlib.crc32(f"{args.seed}/{run}".encode())
                random.seed(seed)
                torch.manual_seed(seed)
                np.random.seed(seed)
                rng = np.random.default_rng(seed)
                groups = xc.patient_ids(d, rows, mapping)
                train_positions, eval_positions = xc.patient_split(groups, k, seed)
                tr, ev = rows[train_positions], rows[eval_positions]
                if args.max_eval:
                    ev = ev[: args.max_eval]
                Ytr = Yall[tr]
                fin = np.isfinite(Ytr)
                cnt = fin.sum(0)
                mu = np.where(cnt > 0, np.nansum(Ytr, 0) / np.maximum(cnt, 1), 0)
                sdv = np.sqrt(
                    np.where(
                        cnt > 0, np.nansum((Ytr - mu) ** 2, 0) / np.maximum(cnt, 1), 0
                    )
                )
                use = (cnt >= 3) & (sdv > 1e-8)
                Z = np.where(
                    fin & use, (Ytr - mu) / np.where(sdv > 0, sdv, 1), 0
                ).astype(np.float32)
                M = (fin & use).astype(np.float32)
                model.load_state_dict(sd0)
                model.train()
                for p_ in model.enc.parameters():
                    p_.requires_grad_(not args.freeze_encoder)
                opt = torch.optim.Adam(
                    [p_ for p_ in model.parameters() if p_.requires_grad],
                    lr=args.lr,
                    amsgrad=True,
                )
                nstep, losses = 0, []
                for ep in range(args.epochs):
                    order = rng.permutation(len(tr))
                    for b in range(0, len(order), args.batch):
                        r = order[b : b + args.batch]
                        opt.zero_grad()
                        so = enc_batch(Xall[tr[r]])
                        tot = 0.0
                        cis = rng.permutation(len(chunks))
                        msum = M[r].sum()
                        for j, ci in enumerate(cis):
                            ch = chunks[ci]
                            y = dec_chunk(so, len(r), ch)
                            mk = T(M[r][:, ch])
                            loss = (((y - T(Z[r][:, ch])) ** 2) * mk).sum() / max(
                                msum, 1
                            )
                            loss.backward(retain_graph=j < len(cis) - 1)
                            tot += loss.item()
                        opt.step()
                        losses.append(tot)
                        nstep += 1
                        if args.max_steps and nstep >= args.max_steps:
                            break
                    if args.max_steps and nstep >= args.max_steps:
                        break
                P = predict(Xall[ev])
                r_ev, n_ev = xc.pearson_cols(P[:, pcol], Yall[ev][:, pcol])
                np.savez_compressed(
                    os.path.join(out_dir, run + ".npz"),
                    train=np.array(d["prot"].index[tr], dtype=str),
                    eval=np.array(d["prot"].index[ev], dtype=str),
                    pred=P[:, pcol].astype(np.float32),
                    seed=seed,
                    train_groups=groups[train_positions],
                    eval_groups=groups[eval_positions][: len(ev)],
                    proteins=np.array(common, dtype=str),
                    r=r_ev,
                    n=n_ev,
                    losses=np.array(losses),
                )
                rec = dict(
                    run=run,
                    seed=seed,
                    platform=plat,
                    cohort=c,
                    k=k,
                    draw=draw,
                    n_eval=len(ev),
                    steps=nstep,
                    first_loss=losses[0],
                    last_loss=losses[-1],
                    median_r=float(np.nanmedian(r_ev)),
                    seconds=round(time.time() - t0, 1),
                )
                pd.DataFrame([rec]).to_csv(
                    prog_path,
                    mode="a",
                    header=not os.path.exists(prog_path),
                    index=False,
                )
                print(rec, flush=True)
print("done")
