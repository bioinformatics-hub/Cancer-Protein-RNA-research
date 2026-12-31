"""Fair cross-run comparison on a common cohort and test, including unscored targets."""

from .run import *


def compare(folders, out):
    pieces = []
    baseline = None
    for folder in folders:
        plan = read(folder / "plan.json")
        key = sha(folder / "plan.json")
        sig = [
            plan["splits"],
            plan["width"],
            plan["synthetic"],
            plan["code"],
            {
                k: plan["hashes"][k]
                for k in (
                    "samples.csv",
                    "rna.npy",
                    "protein.npy",
                    "protein.json",
                    "rna.json",
                )
            },
            {k: plan["config"][k] for k in ("min_n", "threshold", "include_status")},
        ]
        if baseline is None:
            baseline = sig
        check(sig == baseline, "Different datasets, splits, code, threshold or panel")
        check(
            all(valid_part(folder, i, key) for i in range(len(plan["tasks"]))),
            "Invalid parts. Run score first.",
        )
        a = pd.read_csv(
            folder / "protein_scores.csv.gz",
            dtype={"fold": str},
            keep_default_na=False,
            na_values={"r": [""], "rho": [""]},
        )
        a["method"] = folder.name + "/" + a.model + "/" + a.norm + "/" + a.aggregation
        pieces.append(a)
    out.mkdir(exist_ok=False, parents=True)
    records = []
    for group, f in pd.concat(pieces).groupby(
        ["id", "experiment", "fold", "arm", "cohort", "status"]
    ):
        f = f[f.eligible]
        if f.empty:
            continue
        r = f.pivot(index="protein", columns="method", values="r")
        check(f.groupby("method").size().eq(len(r)).all(), "Eligible targets differ")
        common = r.dropna()
        for k in r:
            records.append(
                [
                    *group,
                    k,
                    len(r),
                    r[k].count(),
                    len(common),
                    common[k].median(),
                    r[k].median(),
                    (r[k] >= baseline[-1]["threshold"]).mean(),
                ]
            )
    a = pd.DataFrame(
        records,
        columns="id experiment fold arm cohort status method eligible defined common common_median median sufficiency".split(),
    )
    check(not a.empty, "No eligible comparisons")
    a.to_csv(out / "comparison.csv", index=False)
    save(
        out / "origin.json",
        {
            str(f): [sha(f / "plan.json"), sha(f / "protein_scores.csv.gz")]
            for f in folders
        },
    )
    from .plots import plt, teal, blue, grey

    for (i, c, s), v in a.groupby(["id", "cohort", "status"]):
        v = v.sort_values("sufficiency")
        y = np.arange(len(v))
        fig, ax = plt.subplots(figsize=(10, 2 + 0.32 * len(v)), layout="constrained")
        ax.barh(y, v.defined / v.eligible * 100, color="#DCE7EA", label="Defined PCC")
        ax.barh(y, v.sufficiency * 100, color=teal, label="Sufficient")
        tag = (
            "SYNTHETIC"
            if plan["synthetic"]
            else ("PILOT" if plan["config"]["limit"] else "TEST")
        )
        ax.set(
            yticks=y,
            yticklabels=v.method,
            xlim=(0, 100),
            xlabel="Eligible proteins (%)",
        )
        ax.set_title(
            f"{tag}   /   {c}   /   {s}   /   n = {v.eligible.iloc[0]} proteins",
            loc="left",
        )
        ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
        for ext in ["png", "pdf", "svg"]:
            fig.savefig(out / f"comparison_{i}_{c}_{s}.{ext}", dpi=320)
        plt.close(fig)
    print(out / "comparison.csv")
