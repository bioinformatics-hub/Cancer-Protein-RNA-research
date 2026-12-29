"""Test 1: apply the CCLE-fine-tuned scTranslator to the 20 external cohorts WITHOUT refitting.

The model is the 60-epoch fine-tune (z-scored targets, joint chunks) from finetune_ccle.py. Its gene and
protein layout is the CCLE layout of that script, so each external sample is fed in exactly that layout:
gene position i = CCLE gene i, decoder position j = CCLE protein j. Missing RNA is completed with CCLE
development-set medians (manuscript Eq. 7); see extval_core.py for input variants A and B. Nothing external is used
for training, tuning or selection: this is the same protocol as the manuscript's Table 2 ElasticNet.

Usage (from the repository root, GPU, about 2 min):
  python "07. sctranslator/external_transfer.py"
Outputs (results/external_transfer/):
  pred_<variant>_<platform>.npz   predictions for all samples x 5,112 CCLE proteins (CCLE z-units), sample names
  scores_sctranslator.csv         Pearson r per (cohort, protein, variant)
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
import extval_core as xc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sctranslator_repo", default=os.path.join(HERE, "..", "external", "scTranslator"))
ap.add_argument("--ckpt", default=os.path.join(HERE, "data", "scTranslator_10K.pt"), help="base checkpoint (gives the model class and architecture)")
ap.add_argument("--state_dict", default=os.path.join(HERE, "results", "finetune_ccle", "best_state_dict.pt"))
ap.add_argument("--rna", default=os.path.join(HERE, "data", "transcriptomics_filtered.joblib"))
ap.add_argument("--prot", default=os.path.join(HERE, "data", "proteomics_matched.joblib"))
ap.add_argument("--valdata", default=os.path.join(HERE, "data", "val_data"))
ap.add_argument("--raw_dir", default=os.path.join(HERE, "data", "Collection_A"))
ap.add_argument("--variants", nargs="+", default=["A", "B"])
ap.add_argument("--platforms", nargs="+", default=["TMT", "iTRAQ", "LabelFree"])
ap.add_argument("--cohorts", nargs="*", default=None, help="optional subset of cohorts (upper-case names)")
ap.add_argument("--out", default=os.path.join(HERE, "results", "external_transfer"))
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()

sys.path.append(os.path.join(args.sctranslator_repo, "code", "model"))
from performer_enc_dec import scPerformerEncDec  # noqa: F401,E402  (needed to unpickle the checkpoint)

dev = "cuda" if torch.cuda.is_available() else "cpu"
if args.threads:
    torch.set_num_threads(args.threads)
os.makedirs(args.out, exist_ok=True)
ENC, DEC = 20000, 1000

# ---- CCLE layout, exactly as in finetune_ccle.py ----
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
chunks = [np.arange(c, min(c + DEC, len(prots))) for c in range(0, len(prots), DEC)]
print(f"layout: {len(genes)} genes, {len(prots)} proteins, device {dev}", flush=True)

try:
    model = torch.load(args.ckpt, map_location=dev, weights_only=False)
except TypeError:
    model = torch.load(args.ckpt, map_location=dev)
sd = torch.load(args.state_dict, map_location=dev)
missing, unexpected = model.load_state_dict(sd, strict=True), None
model.eval()


@torch.no_grad()
def predict(Xn):
    out = np.zeros((len(Xn), len(prots)), np.float32)
    t = lambda a: torch.from_numpy(a).to(dev)
    for b in range(0, len(Xn), args.batch):
        xb = Xn[b:b + args.batch]
        B = len(xb)
        x = np.zeros((B, ENC), np.float32); x[:, :len(genes)] = xb
        gi = np.zeros((B, ENC), np.int64); gi[:, :len(genes)] = gids
        gm = np.zeros((B, ENC), bool); gm[:, :len(genes)] = True
        enc = model.enc(t(x), t(gi), return_encodings=True, mask=t(gm))
        so = model.translator(enc.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        for ch in chunks:
            pi = np.zeros((B, DEC), np.int64); pi[:, :len(ch)] = pids[ch]
            pm = np.zeros((B, DEC), bool); pm[:, :len(ch)] = True
            out[b:b + B, ch] = model.dec(so.clone(), t(pi), mask=t(pm)).reshape(B, -1)[:, :len(ch)].float().cpu().numpy()
    return out


# sanity check: the loaded weights must reproduce the CCLE test-set result of the fine-tune
Xc = xc.minmax_rows(rna[genes].values.astype(np.float32))
Y = prot[prots].values.astype(np.float32)
pc = predict(Xc[te])
r_ccle, _ = xc.pearson_cols(pc, Y[te])
print(f"CCLE held-out 74 lines, protein-wise r: mean {np.nanmean(r_ccle):.4f} (fine-tune log: 0.438)", flush=True)

EXT = xc.load_external(args.valdata, args.raw_dir)
scores = []
for plat in args.platforms:
    d = EXT[plat]
    keep = np.ones(len(d["cohort"]), bool) if not args.cohorts else np.isin(d["cohort"], args.cohorts)
    if not keep.any():
        continue
    rna_e, prot_e, coh = d["rna"][keep], d["prot"][keep], d["cohort"][keep]
    common = [p for p in prots if p in prot_e.columns]
    pcol = np.array([prots.index(p) for p in common])
    for v in args.variants:
        t0 = time.time()
        Xe, miss = xc.model_inputs(rna_e, coh, genes, med, v)
        P = predict(xc.minmax_rows(Xe))
        np.savez_compressed(os.path.join(args.out, f"pred_{v}_{plat}.npz"), pred=P, samples=np.array(rna_e.index, dtype=str),
                            proteins=np.array(prots, dtype=str), completed_fraction=miss.mean(1))
        s = xc.score_by_cohort(P[:, pcol], prot_e[common], coh, "scTranslator_ft", v)
        scores.append(s)
        med_r = s.groupby("cohort").r.median()
        print(f"{plat} variant {v}: {keep.sum()} samples in {time.time() - t0:.0f}s; completed genes "
              f"{miss.mean():.1%}; cohort median r: " + ", ".join(f"{c} {x:.3f}" for c, x in med_r.items()), flush=True)
        pd.concat(scores).to_csv(os.path.join(args.out, "scores_sctranslator.csv"), index=False)
print("done")
