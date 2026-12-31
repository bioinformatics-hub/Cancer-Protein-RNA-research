"""Generate review candidates. An apparent patient key is not proof of identity."""

from .io import *


def annotate(d):
    m = table(d / "samples.csv")
    patients = []
    state = []
    for a in m.itertuples():
        k = a.cohort
        s = a.sample_id
        tag = ""
        p = ""
        if k == "BRAIN":
            p = s.split("_")[0]
        elif k == "LIVER_VAL" and re.fullmatch("[NT][0-9]+", s):
            p = s[1:]
            tag = "normal" if s[0] == "N" else "tumor"
        elif k in ["LIVER", "LUNG", "HEADNECK_2021"] and s[-1] in "TPN":
            p = s[:-1]
            tag = {"N": "normal", "T": "tumor", "P": ""}[s[-1]]
        elif k == "RENAL_2019" and s.endswith(("_Normal", "_Tumor")):
            p, tag = s.rsplit("_", 1)
            tag = tag.lower()
        elif k in ["LUNG2021", "LUNG_VAL"]:
            p = s.removesuffix(".N")
            tag = "normal" if s.endswith(".N") else ""
        elif k in ["COLON", "BREAST_2016", "OVARY_2016"]:
            fields = s.removeprefix("TCGA-").split("-")
            p = "TCGA-" + "-".join(fields[:2])
            if len(fields) > 2:
                tag = {"01": "tumor", "11": "normal"}.get(fields[2][:2], "")
        elif k.startswith("APOLLO-"):
            p = s
            tag = "tumor"
        elif a.role == "cell":
            p = s
            tag = "cell"
        if p.startswith(("C3L", "C3N")):
            p = p.replace(".", "-")
        elif p and not p.startswith(("TCGA-", "AP-")):
            p = k + "/" + p
        patients.append(p)
        state.append(tag)
    m["candidate_id"] = patients
    m["candidate_status"] = state
    m["candidate_repeat"] = m.candidate_id.ne("") & m.duplicated("candidate_id", False)
    m.to_csv(d / "audit/patient_candidates.csv", index=False)
    m.groupby("cohort").agg(
        rows=("sample_id", "size"),
        candidate_repeat_rows=("candidate_repeat", "sum"),
        candidate_ids=("candidate_id", lambda x: x[x != ""].nunique()),
    ).to_csv(d / "audit/candidate_counts.csv")


def panel(d):
    folder = d / "audit"
    q = table(folder / "inventory.csv")
    u = q[
        q.platform.eq("TMT")
        & q.cohort.ne("CCLE")
        & ~q.cohort.str.startswith(("APOLLO", "KNCC"))
    ].cohort.tolist()
    m = table(d / "samples.csv")
    u = [k for k in u if k in set(m.loc[m.role == "clinical", "cohort"])]
    a = q.cohort[q.cohort.isin(m.loc[m.role == "clinical", "cohort"])].tolist()
    if "CCLE" not in set(q.cohort) or not u:
        return
    records = []
    for kind in ["genes", "proteins"]:
        t = pd.read_csv(folder / (kind + "_presence.csv.gz"), index_col=0)
        for tag, names in [
            ("TMT", u),
            ("TMT+CCLE", u + ["CCLE"]),
            ("all clinical", a),
            ("all clinical+CCLE", a + ["CCLE"]),
        ]:
            keep = t[names].all(axis=1)
            records.append(
                [kind, tag, len(names), keep.sum(), t[names].any(axis=1).sum()]
            )
            (folder / (kind + "_" + tag.replace(" ", "_") + ".txt")).write_text(
                "\n".join(t.index[keep].astype(str))
            )
        if len(u) == 12:
            v = t[u].sum(axis=1)
            pd.DataFrame(
                [
                    dict(
                        at_least=k,
                        all=int((v >= k).sum()),
                        also_CCLE=int(((v >= k) & (t.CCLE == 1)).sum()),
                    )
                    for k in range(1, 13)
                ]
            ).to_csv(folder / (kind + "_breadth.csv"), index=False)
    pd.DataFrame(
        records, columns=["feature", "panel", "cohorts", "intersection", "union"]
    ).to_csv(folder / "panels.csv", index=False)


def v2(directory):
    base = localpaths()[2] / "full369"
    archive = base / "archive"
    correct = base / "corrected"
    for d in (archive, correct):
        for f, h in read(d / "predictions.json").items():
            check(sha(d / f) == h, "Changed predictions " + str(d / f))
    a, b = [
        pd.read_csv(j / "XGB_test.csv").set_index("protein") for j in (archive, correct)
    ]
    check(a.index.equals(b.index) and a.index.is_unique and len(a) == 5113, "V2 order")
    directory.mkdir(parents=True, exist_ok=True)
    s = a[["pcc", "mse", "cosine"]].join(
        b[["pcc", "mse", "cosine"]], lsuffix="_archive", rsuffix="_corrected"
    )
    s["delta"] = s.pcc_corrected - s.pcc_archive
    s.to_csv(directory / "v2_changes.csv")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for j in ["archive", "corrected"]:
        ax[0].hist(
            s["pcc_" + j].dropna(),
            bins=np.linspace(-1, 1, 51),
            histtype="step",
            lw=1.6,
            label=j,
        )
    ax[0].set(xlabel="Held-out PCC", ylabel="Proteins")
    ax[0].legend(frameon=False)
    ax[1].hexbin(s.pcc_archive, s.pcc_corrected, gridsize=55, mincnt=1, cmap="viridis")
    ax[1].plot([-1, 1], [-1, 1], "--", color="gray")
    ax[1].set(xlabel="Archived PCC", ylabel="Corrected PCC", aspect="equal")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(directory / ("v2_changes." + ext), dpi=320)
    print(s.describe())
