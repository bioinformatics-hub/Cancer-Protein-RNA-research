"""Small CPU regression suite. No research files required."""

import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import prna as p
from unittest.mock import patch


class TestRevision(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        rng = np.random.default_rng(42)
        self.x = pd.DataFrame(
            rng.normal(size=(369, 7)),
            columns=list("ABCDEFG"),
            index=[f"s{i}" for i in range(369)],
        )
        self.y = self.x[["A", "B"]] * 2 + rng.normal(size=(369, 2)) * 0.2

    def test_pcc(self):
        a = np.array([[0.1, 1, 1], [0.1, 2, 2], [0.1, 3, 3], [0.1, 4, 4]])
        b = a.copy()
        b[1, 2] = np.nan
        s = p.metrics(a, b)
        self.assertTrue(np.isnan(s.pcc[0]))
        self.assertEqual(s.n[2], 3)
        y = pd.DataFrame(a)
        wide, values = p.paired(y, {"a": y, "b": pd.DataFrame(b)})
        self.assertEqual(list(wide.index), [1, 2])
        self.assertEqual(values["a"].n[2], 3)

    def test_patients(self):
        groups = np.repeat(np.arange(19), 2)
        a, b = p.xc.patient_split(groups, 10, 2)
        self.assertEqual(len(a), 10)
        self.assertFalse(set(groups[a]) & set(groups[b]))
        self.assertRaises(ValueError, p.xc.patient_split, groups, 9, 2)
        self.assertTrue(np.array_equal(a, p.xc.patient_split(groups, 10, 2)[0]))

    def test_fold(self):
        for mode in ["rank", "qbin50", "none", "zscore"]:
            x = self.x.iloc[:10].round()
            en = p.E.apply_normalizer(x, p.E.fit_normalizer(x, mode))
            xg = p.X.apply_normalizer_to_frame(x, p.X.fit_normalizer(x, mode))
            np.testing.assert_allclose(en, xg, atol=1e-6)
        with patch.object(
            p.X, "spearman_abs_corr_topk", wraps=p.X.spearman_abs_corr_topk
        ) as spy:
            p.fit_one(
                self.x,
                self.y,
                "A",
                "XGB",
                self.folder / "x.h5",
                1,
                dict(n_estimators=[4]),
                3,
            )
            self.assertEqual(
                [len(c.args[0]) for c in spy.call_args_list], [295, 196, 197, 197]
            )

    def test_native(self):
        root = self.folder / "brain"
        root.mkdir()
        pd.DataFrame({"ensembl_gene_id": ["ENSG1"], "gene_symbol": ["A"]}).to_csv(
            root / "rows_metadata.csv", index=False
        )
        for k in ["RNA", "protein"]:
            a = self.x.iloc[:12, :3].T.copy()
            a.iloc[1, 3] = np.nan
            a.to_csv(root / f"{k}_matrix_3row12col.txt", sep="\t")
        with patch.object(p.xc, "GROUPS", {"LabelFree": ["brain"]}):
            d = p.xc.load_external("does_not_exist", self.folder)["LabelFree"]
            self.assertEqual(d["sample_id"][3], "s3")
            self.assertTrue(np.isnan(d["prot"].iloc[3, 1]))
            self.assertAlmostEqual(d["prot"].iloc[3, 0], self.x.iloc[3, 0], places=5)
            med = self.x.iloc[12:].median()
            arr, _ = p.xc.model_inputs(d["rna"], d["cohort"], self.x.columns, med, "A")
            self.assertAlmostEqual(arr[3, 1], med.iloc[1], places=5)

    def test_log(self):
        x = pd.DataFrame([[3.0, 7.0], [15.0, 31.0]], columns=["A", "B"])
        a, _ = p.xc.model_inputs(
            x, np.array(["BRAIN", "OTHER"]), x.columns, x.median(), "Log"
        )
        np.testing.assert_array_equal(a, [[2, 3], [15, 31]])
        np.testing.assert_array_equal(x.to_numpy(), [[3, 7], [15, 31]])

    def test_metadata(self):
        f = self.folder / "map.csv"
        f.write_text("cohort,sample_id,patient_id\nA,s1,unknown\n")
        self.assertRaises(ValueError, p.xc.patient_map, f)
        f.write_text("cohort,sample_id,patient_id\nA,s1,p1\nA,s1,p2\n")
        self.assertRaises(ValueError, p.xc.patient_map, f)

    def test_ridge(self):
        a = self.x.values
        tr = np.arange(20)
        ev = np.arange(20, 40)

        def fit(y):
            return p.ridge_update(
                a, y, a[:, :2], [np.arange(3)] * 2, tr, ev, np.repeat(np.arange(10), 2)
            )

        y = self.y.values.copy()
        pred, l = fit(y)
        y[ev] += 100
        np.testing.assert_allclose(pred, fit(y)[0])
        self.assertTrue(np.isfinite(pred).all())

    def test_both_fits_and_external(self):
        p.out = self.folder
        p.args = SimpleNamespace(threads=1)
        x, y = self.x, self.y
        tr, te = p.xc.ccle_split()
        for model, grid in [
            ("EN", dict(alpha=[0.01], l1_ratio=[0.5])),
            ("XGB", dict(n_estimators=[4])),
        ]:
            for i, col in enumerate(y.columns):
                f = p.hpath(model, i)
                p.fit_one(x, y, col, model, f, 1, grid)
                art = p.pv.load_h5_artifact(f)
                self.assertEqual(
                    len(
                        art.get(
                            "training_samples", art.get("training_samples_final_model")
                        )
                    ),
                    295,
                )
                np.testing.assert_allclose(
                    art["normalizer"]["mean"],
                    x.iloc[tr].values.astype(np.float32).mean(0),
                    atol=1e-6,
                )
        d = dict(rna=x.iloc[te], prot=y.iloc[te], cohort=np.repeat("BRAIN", len(te)))
        (p.out / "transfer").mkdir()
        (p.out / "ft").mkdir()
        state = p.out / "ft/best_state_dict.pt"
        state.write_bytes(b"fixture")
        (p.out / "native.joblib").write_bytes(b"fixture data")
        np.savez(
            p.out / "ft/layout.npz", proteins=["A", "B"], sd=[1.0, 1.0], mu=[0.0, 0.0]
        )
        np.savez(
            p.out / "transfer/pred_A_LabelFree.npz",
            samples=list(d["prot"].index),
            proteins=["A", "B"],
            pred=d["prot"].values,
            checkpoint=p.xc.sha(state),
            variant="A",
            prepared=p.xc.sha(p.out / "native.joblib"),
        )
        data = {"LabelFree": d}
        pred, _ = p.predict_external(data, x, y, tr, te, x.iloc[tr].median(), "A")
        p.evaluate(data, pred, p.out / "eval", False)
        for m in ["EN", "XGB"]:
            for i, col in enumerate(y.columns):
                art = p.pv.load_h5_artifact(p.hpath(m, i))
                np.testing.assert_allclose(
                    pred[m][col], p.pv.predict_artifact(art, x.iloc[te]), atol=1e-5
                )
        self.assertTrue((p.out / "eval/Table2.csv").exists())
        (p.out / "native.joblib").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Transfer source mismatch"):
            p.predict_external(data, x, y, tr, te, x.iloc[tr].median(), "A")


if __name__ == "__main__":
    unittest.main()
