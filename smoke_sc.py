"""Integration test with a toy Torch model. No real data, GPU or upstream weights."""

import sys, tempfile, pickle, subprocess
from pathlib import Path
import joblib
import torch
import numpy as np
import pandas as pd
import prna as p
from types import SimpleNamespace


def smoke():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        up = t / "code/model"
        dic = up / "ID_dic"
        dic.mkdir(parents=True)
        (up / "performer_enc_dec.py").write_text("""import torch
class Encoder(torch.nn.Module):
 def forward(self,x,gi,return_encodings,mask):
    return x.unsqueeze(-1)
class Decoder(torch.nn.Module):
 def forward(self,x,pi,mask):
    return x
class Project(torch.nn.Module):
 def __init__(self):
    super().__init__()
    self.scale=torch.nn.Parameter(torch.ones(1))
 def forward(self,x):
    return x[:,:,:1000]*self.scale
class scPerformerEncDec(torch.nn.Module):
 def __init__(self):
    super().__init__()
    self.enc=Encoder()
    self.translator=Project()
    self.dec=Decoder()
""")
        sys.path.insert(0, str(up))
        from performer_enc_dec import scPerformerEncDec

        torch.save(scPerformerEncDec(), t / "base.pt")
        for key, v in [
            ("hgs_to_EntrezID", dict(zip("ABCDEF", range(1, 7)))),
            ("EntrezID_to_myID", {i: i for i in range(1, 7)}),
        ]:
            (dic / (key + ".pkl")).write_bytes(pickle.dumps(v))
        rng = np.random.default_rng(42)
        x = pd.DataFrame(
            rng.normal(size=(369, 6)),
            columns=list("ABCDEF"),
            index=[f"line{i}" for i in range(369)],
        )
        y = x[["A", "B"]] * 2
        joblib.dump(x, t / "x")
        joblib.dump(y, t / "y")
        base = ["--rna", t / "x", "--prot", t / "y"]
        common = base + ["--sctranslator_repo", t, "--ckpt", t / "base.pt"]

        def run(name, *a):
            subprocess.run(
                [sys.executable, str(p.SC / (name + ".py")), *map(str, a)], check=True
            )

        run(
            "finetune_ccle", *common, "--epochs", 1, "--max_steps", 2, "--out", t / "ft"
        )
        run(
            "ccle_benchmark_metrics",
            *base,
            "--pred",
            t / "ft/test_predictions.npz",
            "--out",
            t / "ft/summary.csv",
        )
        d = dict(
            rna=x.iloc[:40],
            prot=y.iloc[:40],
            cohort=pd.Index(["BRAIN"] * 40),
            sample_id=x.index[:40],
        )
        data = {"LabelFree": d}
        joblib.dump(data, t / "native.joblib")
        opts = common + [
            "--prepared",
            t / "native.joblib",
            "--state_dict",
            t / "ft/best_state_dict.pt",
            "--platforms",
            "LabelFree",
        ]
        run("external_transfer", *opts, "--out", t / "transfer")
        patient = t / "patients.csv"
        pd.DataFrame(
            dict(
                cohort="BRAIN",
                sample_id=x.index[:40],
                patient_id=np.repeat(np.arange(20), 2),
            )
        ).to_csv(patient, index=False)
        run(
            "external_fewshot",
            *opts,
            "--patients",
            patient,
            "--epochs",
            1,
            "--max_steps",
            1,
            "--out",
            t / "few",
        )
        p.out = t
        p.patients = patient
        p.args = SimpleNamespace(threads=1)
        p.matched = t / "missing"
        p.zero = t / "zero.npz"
        np.savez(
            p.zero,
            predictions=y.values,
            cell_names=list(x.index),
            protein_names=list(y.columns),
        )
        tr, te = p.xc.ccle_split()
        for model, grid in [
            ("EN", dict(alpha=[0.01], l1_ratio=[0.5])),
            ("XGB", dict(n_estimators=[6])),
        ]:
            for i, col in enumerate(y.columns):
                p.fit_one(x, y, col, model, p.hpath(model, i), 1, grid)
        p.report_ccle(x, y, tr, te, False)
        pred, idx = p.predict_external(data, x, y, tr, te, x.iloc[tr].median(), "A")
        p.evaluate(data, pred, t / "native_A", False)
        joblib.dump((pred, idx), t / "pred_A.joblib")
        (t / "pred_A.sha256").write_text(p.xc.sha(t / "pred_A.joblib"))
        p.few_report(data, x, y, tr, x.iloc[tr].median())
        assert len(pd.read_csv(t / "few/draws.csv")) == 6
        import revision_figures as rf

        (t / "ccle_preview").rename(t / "ccle")
        pd.DataFrame(
            dict(Gene=["A", "B"], **{"Protein class": ["Enzymes", "Transporters"]})
        ).to_csv(t / "atlas.tsv", sep="\t", index=False)
        rf.run(t, {"hpa": "atlas.tsv"}, t, p.pv.COHORT_TABLE)
        assert (t / "figures/Fig4.pdf").exists()
        print("Toy integration passed")


if __name__ == "__main__":
    smoke()
