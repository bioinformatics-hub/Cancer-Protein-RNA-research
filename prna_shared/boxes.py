"""Vector panels. Source table is a score export, no hand-entered performance."""

from .plots import *
from matplotlib.patches import Rectangle


def board(title, caption, h):
    fig = plt.figure(figsize=(10, h), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(h * 10, 0))
    ax.axis("off")

    def txt(x, y, s, size=11, bold=False, color=ink, ha="left"):
        ax.text(
            x,
            y,
            s,
            size=size,
            weight="bold" if bold else "normal",
            va="center",
            ha=ha,
            color=color,
        )

    def box(x, y, w, b, c, edge="none"):
        ax.add_patch(Rectangle((x, y), w, b, fc=c, ec=edge, lw=0.6))

    txt(3, 3.8, title, 18, True)
    txt(3, 7.3, caption, 10, False, grey)
    return fig, txt, box


def write(fig, d, n):
    d.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(d / (n + "." + ext), dpi=210, pad_inches=0.045)
    plt.close(fig)


def cards(o, norm="z", idx=0, cohort=None, status=None):
    plan = read(o / "plan.json")
    cfg = plan["config"]
    f = pd.read_csv(o / "cascade.csv")
    f = f[(f.norm == norm) & (f.id == idx)]
    if cohort:
        f = f[f.cohort == cohort]
    if status:
        f = f[f.status == status]
    check(
        f[["cohort", "status"]].drop_duplicates().shape[0] == 1,
        "Specify one cohort and status",
    )
    q = f.iloc[0]
    tag = (
        "SYNTHETIC TEST" if plan["synthetic"] else ("PILOT" if cfg["limit"] else "TEST")
    )
    z = f.set_index("assigned").reindex(cfg["order"] + ["abstain"])
    check(not z.total.isna().any() and z.total.sum() > 0, "Missing assignments")
    total = int(z.total.sum())
    passed = int(z.passed.sum())
    abstain = int(z.loc["abstain", "total"])
    assigned = total - abstain
    h = 3.0 + len(z) * 0.57
    fig, t, r = board(
        "Which assignments hold up on the test set?",
        f"{tag}    /    {q.cohort}    /    {q.n_train} source rows    /    {q.n_test} test rows    /    {norm}    /    Pearson r ≥ {cfg['threshold']:.2f}",
        h,
    )
    for j, (k, num, co, bg) in enumerate(
        [
            ("Eligible proteins", total, ink, "#EBF0F5"),
            ("Assigned before test", assigned, blue, "#E3EFF9"),
            ("Confirmed on test", passed, teal, "#DEF2EB"),
            ("Not confirmed", assigned - passed, red, "#F9ECE2"),
        ]
    ):
        x = 3 + j * 24
        r(x, 10, 22, 9, bg)
        t(x + 1.5, 12.5, k, 10, True, co)
        t(x + 1.5, 16.3, str(num), 16, True, co)
    t(3, 22.4, "Selected model", 10, True)
    t(
        25,
        22.4,
        "One square per protein" if total <= 30 else "Protein count by outcome",
        10,
        True,
    )
    t(97, 22.4, "Confirmed / assigned", 10, True, ink, "right")
    scale = 55 / max(z.total.max(), 1)
    for i, (name, a) in enumerate(z.iterrows()):
        y = 26 + i * 5.7
        t(3, y + 1.2, label(name), 11, True)
        if total <= 30:
            for j in range(int(a.total)):
                r(
                    25 + j * min(4, scale),
                    y - 0.2,
                    min(3, scale * 0.86),
                    2.85,
                    (
                        "#B3C3CD"
                        if name == "abstain"
                        else teal if j < a.passed else "#EBA878"
                    ),
                )
        else:
            r(
                25,
                y - 0.2,
                scale * a.total,
                2.85,
                "#B3C3CD" if name == "abstain" else "#EBA878",
            )
            r(25, y - 0.2, scale * a.passed, 2.85, teal)
        t(
            97,
            y + 1.2,
            (
                f"{int(a.total)} unassigned"
                if name == "abstain"
                else (
                    f"{int(a.passed)} / {int(a.total)}" if a.total else "No assignments"
                )
            ),
            10.6,
            True,
            ink,
            "right",
        )
    r(3, 10 * h - 5, 94, 0.12, "#C6D8DE")
    t(
        3,
        10 * h - 2.5,
        f"Confirmed on all eligible targets   {passed}/{total}  ({passed/total:.1%})",
        11,
        True,
        teal,
    )
    t(
        97,
        10 * h - 2.5,
        (
            f"Confirmed among assigned   {passed}/{assigned}  ({passed/assigned:.1%})"
            if assigned
            else "No assignments"
        ),
        11,
        True,
        ink,
        "right",
    )
    n = f"sufficiency_{idx}_{q.cohort}_{q.status}_{norm}"
    write(fig, o / "figures", n)
    z.to_csv(o / "figures" / (n + ".csv"))
    return n


def split_panel(m, d):
    a = m[m.role.eq("clinical") & m.platform.eq("TMT")]
    cc = m[m.role.eq("cell")]
    check(
        len(a) == 1924 and len(cc) == 369 and cc.tissue.str.len().gt(0).all(),
        "Expected full Xu / CCLE map",
    )
    lung = a[a.tissue == "LUNG"]
    n = len(lung)
    nl = (cc.tissue == "LUNG").sum()
    fig, t, r = board(
        "Holding out one study or an entire tissue",
        "Lung example    /    source counts before donor and tumour filtering    /    12 clinical TMT cohorts + CCLE",
        5.7,
    )
    for x, title, sub in [
        (3, "A    Leave one cohort out", "Can we transfer to another lung study?"),
        (52, "B    Leave one tissue out", "Can we transfer without lung data?"),
    ]:
        t(x, 12, title, 12.5, True)
        t(x, 15.2, sub, 10, False, grey)
        selected = lung[lung.cohort == "LUNG2021"] if x == 3 else lung
        l = 0 if x == 3 else nl
        items = [
            (
                "TRAIN",
                f"{len(a)-len(selected):,} clinical samples",
                f"{a.cohort.nunique()-selected.cohort.nunique()} cohorts  ·  {n-len(selected)} lung samples remain",
                teal,
                "#E3F3EF",
            ),
            (
                "ADD",
                f"{len(cc)-l} CCLE lines",
                (
                    f"All {nl} lung-lineage lines retained"
                    if not l
                    else f"{nl} lung-lineage lines excluded"
                ),
                blue,
                "#E9F0F9",
            ),
            (
                "TEST",
                f"{len(selected)} held-out samples",
                "LUNG2021 only" if x == 3 else "3 lung cohorts scored separately",
                red,
                "#FAEEE5",
            ),
        ]
        for i, (tag, label_, text_, col, bg) in enumerate(items):
            y = 18 + 10 * i
            r(x, y, 45, 8.5, bg)
            t(x + 1.5, y + 4.2, tag, 9.3, True, col)
            t(x + 10.2, y + 2.8, label_, 11.1, True, col)
            t(x + 10.2, y + 6.1, text_, 9.5)
        t(
            x,
            50.4,
            f"Mixed training   {len(a)-len(selected)+len(cc)-l:,} rows",
            12,
            True,
        )
    t(
        3,
        54.4,
        "Compare clinical-only, CCLE-only and mixed models on the same held-out samples. Remove all shared donors.",
        10,
        False,
        grey,
    )
    write(fig, d, "pRNA_LOCO_LOTO")
