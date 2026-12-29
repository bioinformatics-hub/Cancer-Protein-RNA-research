"""Apply the CCLE checkpoint to prepared external matrices. Run python prna.py transfer.
The joint evaluation is python prna.py external. Standalone scores are exploratory."""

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
ap.add_argument(
    "--sctranslator_repo", default=os.path.join(HERE, "..", "external", "scTranslator")
)
ap.add_argument(
    "--ckpt",
    default=os.path.join(HERE, "data", "scTranslator_10K.pt"),
    help="base checkpoint (gives the model class and architecture)",
)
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
ap.add_argument("--variants", nargs="+", default=["A"])
ap.add_argument("--platforms", nargs="+", default=["TMT", "iTRAQ", "LabelFree"])
ap.add_argument(
    "--cohorts",
    nargs="*",
    default=None,
    help="optional subset of cohorts (upper-case names)",
)
ap.add_argument("--out", default=os.path.join(HERE, "results", "external_transfer"))
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--threads", type=int, default=0)
import joblib

ap.add_argument("--prepared")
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
xc.validate_layout(args.state_dict, genes, gids, prots, pids, rna, prot, args.ckpt)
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
        xb = Xn[b : b + args.batch]
        B = len(xb)
        x = np.zeros((B, ENC), np.float32)
        x[:, : len(genes)] = xb
        gi = np.zeros((B, ENC), np.int64)
        gi[:, : len(genes)] = gids
        gm = np.zeros((B, ENC), bool)
        gm[:, : len(genes)] = True
        enc = model.enc(t(x), t(gi), return_encodings=True, mask=t(gm))
        so = (
            model.translator(enc.transpose(1, 2).contiguous())
            .transpose(1, 2)
            .contiguous()
        )
        for ch in chunks:
            pi = np.zeros((B, DEC), np.int64)
            pi[:, : len(ch)] = pids[ch]
            pm = np.zeros((B, DEC), bool)
            pm[:, : len(ch)] = True
            out[b : b + B, ch] = (
                model.dec(so.clone(), t(pi), mask=t(pm))
                .reshape(B, -1)[:, : len(ch)]
                .float()
                .cpu()
                .numpy()
            )
    return out


# Validate loading with saved predictions, without re-scoring held-out outcomes.
with np.load(
    os.path.join(os.path.dirname(args.state_dict), "test_predictions.npz")
) as saved:
    Xc = xc.minmax_rows(rna[genes].values.astype(np.float32))
    if list(saved["test_lines"]) != list(rna.index[te]):
        raise ValueError("Check test sample order")
    np.testing.assert_allclose(
        predict(Xc[te[:4]]), saved["pred"][:4], rtol=1e-3, atol=1e-4
    )
EXT = (
    joblib.load(args.prepared)
    if args.prepared
    else xc.load_external(args.valdata, args.raw_dir)
)
prepared_digest = xc.sha(args.prepared) if args.prepared else ""
scores = []
for plat in args.platforms:
    d = EXT[plat]
    keep = (
        np.ones(len(d["cohort"]), bool)
        if not args.cohorts
        else np.isin(d["cohort"], args.cohorts)
    )
    if not keep.any():
        continue
    rna_e, prot_e, coh = d["rna"][keep], d["prot"][keep], d["cohort"][keep]
    common = [p for p in prots if p in prot_e.columns]
    pcol = np.array([prots.index(p) for p in common])
    for v in args.variants:
        t0 = time.time()
        Xe, miss = xc.model_inputs(rna_e, coh, rna.columns, med, v)
        Xe = Xe[:, rna.columns.get_indexer(genes)]
        miss = miss[:, rna.columns.get_indexer(genes)]
        P = predict(xc.minmax_rows(Xe))
        np.savez_compressed(
            os.path.join(args.out, f"pred_{v}_{plat}.npz"),
            pred=P,
            prepared=prepared_digest,
            variant=v,
            checkpoint=xc.sha(args.state_dict),
            samples=np.array(rna_e.index, dtype=str),
            proteins=np.array(prots, dtype=str),
            completed_fraction=miss.mean(1),
        )
        s = xc.score_by_cohort(P[:, pcol], prot_e[common], coh, "scTranslator_ft", v)
        scores.append(s)
        med_r = s.groupby("cohort").r.median()
        print(
            f"{plat} variant {v}: {keep.sum()} samples in {time.time() - t0:.0f}s; completed genes "
            f"{miss.mean():.1%}; cohort median r: "
            + ", ".join(f"{c} {x:.3f}" for c, x in med_r.items()),
            flush=True,
        )
        pd.concat(scores).to_csv(
            os.path.join(args.out, f"scores_sctranslator_{v}.csv"), index=False
        )
print("done")
