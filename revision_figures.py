HPA_MACRO_CLASSES = [
    "Enzymes",
    "Metabolic proteins",
    "CD markers",
    "Blood group antigen proteins",
    "Nuclear receptors",
    "Transporters",
    "Ribosomal proteins",
    "G-protein coupled receptors",
    "Voltage-gated ion channels",
    "Predicted membrane proteins",
    "Predicted secreted proteins",
    "Predicted intracellular proteins",
    "Plasma proteins",
    "Transcription factors",
    "RNA polymerase related proteins",
    "RAS pathway related proteins",
    "Citric acid cycle related proteins",
    "Essential proteins",
    "Immunoglobulin genes",
    "T-cell receptor genes",
]
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, false_discovery_control


def bars(df, path):
    ax = df.plot.barh(
        stacked=True,
        figsize=(8, 4),
        color=["#216869", "#427aa1", "#efa64c", "#9c6190", "#dedede"],
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=8)
    ax.set_xlabel("Proteins assigned to first qualifying stage")
    ax.figure.tight_layout()
    ax.figure.savefig(path)
    plt.close(ax.figure)


def hpa(path, ccle, dest):
    tab = pd.read_csv(
        path, sep="\t", usecols=["Gene", "Protein class"], keep_default_na=False
    )
    members = tab.assign(term=tab["Protein class"].str.split(r"[,;]")).explode("term")
    members["term"] = members.term.str.strip().str.lower()
    stages = ["Linear", "EN", "XGB"]
    tests = []
    for threshold in ["0.3", "0.5"]:
        eligible = ccle
        for model in stages:
            win = eligible[threshold] == model
            for term in HPA_MACRO_CLASSES:
                present = eligible.index.isin(
                    members.loc[members.term == term.lower(), "Gene"]
                )
                a = (present & win).sum()
                b = (present & ~win).sum()
                c = (~present & win).sum()
                d = (~present & ~win).sum()
                odds, p = fisher_exact([[a, b], [c, d]])
                tests.append(
                    dict(
                        threshold=threshold,
                        model=model,
                        term=term,
                        a=a,
                        b=b,
                        c=c,
                        d=d,
                        odds=odds,
                        p=p,
                        log2_or=np.log2((a + 0.5) * (d + 0.5) / (b + 0.5) / (c + 0.5)),
                    )
                )
            eligible = eligible[~win]
    t = pd.DataFrame(tests)
    if not (t.a + t.b).sum():
        raise ValueError("No matching HPA classes")
    t["q"] = t.groupby(["threshold", "model"]).p.transform(
        lambda v: false_discovery_control(v.to_numpy())
    )
    t.to_csv(dest / "hpa.csv", index=False)
    mat = t.log2_or.values.reshape(6, -1).T
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_yticks(range(len(mat)), HPA_MACRO_CLASSES, fontsize=8)
    ax.set_xticks(
        range(6), [f"{m}\n{t}" for t in [0.3, 0.5] for m in stages], fontsize=8
    )
    for i, j in zip(*np.where(t.q.values.reshape(6, -1).T < 0.05)):
        ax.text(j, i, "*", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="log2 odds ratio (+0.5 per cell for display)")
    fig.tight_layout()
    fig.savefig(dest / "Fig4.pdf")
    plt.close(fig)


def xu(path, full, lookup, dest):
    book = pd.ExcelFile(path)
    name = next(s for s in ("TableS6", "Table S6", "S6") if s in book.sheet_names)
    t = pd.read_excel(book, sheet_name=name)
    t.columns = [re.sub("[^a-z0-9]", "", str(c).lower()) for c in t.columns]
    t = t.rename(
        columns={
            "shortname": "xu_shortname",
            "pearson": "Xu proxy",
            "correlation": "Xu model",
            "r": "Xu model",
        }
    )
    t.xu_shortname = t.xu_shortname.astype(str).str.strip()
    models = ["Linear", "EN", "XGB", "FT"]
    cols = ["Xu proxy", "Xu model"]
    means = (
        full.groupby("cohort")[models]
        .mean()
        .reset_index()
        .merge(lookup, on="cohort", validate="1:1")
    )
    merged = means.merge(t[["xu_shortname"] + cols], on="xu_shortname", validate="1:1")
    if len(merged) != 20 or merged[cols].isna().any().any():
        raise ValueError("Incomplete Xu mapping")
    merged.to_csv(dest / "xu.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    for j, m in enumerate(models + cols):
        ax.scatter(
            merged[m],
            np.arange(len(merged)) + 0.1 * j,
            label=m,
            marker="s" if j >= 4 else "o",
        )
    ax.set_yticks(np.arange(len(merged)) + 0.25, merged.cohort)
    ax.set_xlabel("Mean protein PCC or published Xu statistic (context only)")
    ax.legend(bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(dest / "Fig7.pdf")
    plt.close(fig)


def run(out, config, root, lookup):
    cc = out / "ccle"
    ex = out / "native_A"
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    order = ["Linear", "EN", "XGB", "FT", "Unresolved"]

    def read(p):
        return pd.read_csv(p, index_col=0, keep_default_na=False)

    if (cc / "pcc_extended_counts.csv").exists():
        bars(
            read(cc / "pcc_extended_counts.csv").reindex(order, fill_value=0).T,
            dest / "Fig3.pdf",
        )
        path = root / config.get(
            "hpa",
            "04. ccle_res_analysis/data/pan_atlas_downloads/hpa_proteinatlas.tsv.zip",
        )
        if path.exists():
            hpa(path, read(cc / "pcc_classical.csv"), dest)
        else:
            print("Missing HPA input:", path)
    if (ex / "common.csv.gz").exists():
        pt = pd.concat(
            [
                read(p)
                .reindex(order, fill_value=0)
                .T.rename(index=lambda t: p.stem.split("_")[1] + " " + t)
                for p in sorted(ex.glob("cascade_*_counts.csv"))
            ]
        )
        bars(pt, dest / "Fig6.pdf")
        path = root / config.get(
            "xu", "05. validation/data/Table0_S1-S8_Combined20220114.xlsx"
        )
        if path.exists():
            xu(path, pd.read_csv(ex / "common.csv.gz"), lookup, dest)
        else:
            print("Missing Xu workbook:", path)
    if (out / "few/cohorts.csv").exists():
        g = pd.read_csv(out / "few/cohorts.csv")
        fig, axes = plt.subplots(1, 2, figsize=(9, 7), sharey=True)
        for ax, (k, b) in zip(axes, g.groupby("k")):
            for m in ["EN", "EN_adapt", "FT", "FT_adapt"]:
                ax.scatter(b[m], b.cohort, label=m, s=14)
            ax.set_xlabel(f"k = {k} samples, mean of draw medians")
        axes[-1].legend(bbox_to_anchor=(1, 1))
        fig.tight_layout()
        fig.savefig(dest / "fewshot.pdf")
        plt.close(fig)
    print("Available plots:", list(dest.glob("*.pdf")))
