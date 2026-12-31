"""One reproducible rendering function per notebook topic. Blank panels are never filled with mock results."""

from .io import *
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from .learn import normalize
from .run import result
from sklearn.decomposition import PCA

teal = "#087568"
ink = "#18364A"
plum = "#75458B"
red = "#B75128"
grey = "#58717C"
blue = "#306D9F"
colors = [teal, blue, plum, red, "#8C6A17", "#3B878F"]
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C9D8DC",
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "axes.prop_cycle": mpl.cycler(color=colors),
    }
)
names = {
    "linear": "Linear",
    "en": "ElasticNet",
    "xgb": "XGBoost",
    "deep": "CNN adaptation",
    "t2p": "Paired encoders",
    "sct": "scTranslator FT",
    "sct0": "scTranslator 10K",
    "abstain": "Abstain",
    "cascade": "Cascade",
    "proxy": "Cognate RNA",
}


def label(x):
    return names.get(x, x)


def heat(q, title, scale=False):
    fig, ax = plt.subplots(
        figsize=(max(6, min(18, 0.48 * q.shape[1] + 3)), max(3.2, 0.35 * len(q) + 1.4)),
        layout="constrained",
    )
    v = q.to_numpy(float)
    signed = title.startswith("Mixed minus")
    opts = {}
    if signed:
        mag = max(1e-5, np.nanmax(np.abs(v)))
        opts = {"vmin": -mag, "vmax": mag}
    im = ax.imshow(
        v,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list(
            "prna", [red, "#FBFAF7", teal] if signed else ["#EBF4F3", teal, ink]
        ),
        **opts,
    )
    ax.set_xticks(range(len(q.columns)), q.columns, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(q)), q.index, fontsize=8)
    if v.size <= 450:
        for i, j in zip(*np.where(np.isfinite(v))):
            ax.text(
                j,
                i,
                f"{v[i,j]:.2f}" if scale else f"{int(v[i,j])}",
                ha="center",
                va="center",
                fontsize=7.6,
                color=(
                    "white"
                    if (
                        abs(im.norm(v[i, j]) - 0.5) > 0.33
                        if signed
                        else im.norm(v[i, j]) > 0.48
                    )
                    else ink
                ),
            )
    fig.colorbar(im, ax=ax, shrink=0.72)
    ax.set_title(title, loc="left", pad=12, weight="bold")
    return fig


def cascade(frame, note):
    z = frame.groupby("assigned", sort=False)[["total", "passed"]].sum()
    den = z.total.sum()
    check(den > 0, "No eligible targets")
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(8, 4.35), height_ratios=[1, 3], layout="constrained"
    )
    n = z.passed.sum()
    ax.set_xlim(0, den)
    ax.set_ylim(-0.7, 1)
    ax.axis("off")
    ax.barh([0], [den], color="#DDE6EB", height=0.58)
    ax.barh([0], [n], color=teal, height=0.58)
    ax.text(
        0,
        0.61,
        f"{n:,} of {den:,} eligible targets met the threshold",
        weight="bold",
        size=13,
    )
    ax.text(
        den, 0.61, f"{100*n/den:.1f}%", ha="right", weight="bold", size=14, color=teal
    )
    y = np.arange(len(z))
    bx.barh(y, z.total, color="#DDE6EB", height=0.54)
    bx.barh(y, z.passed, color=teal, height=0.54)
    bx.set_yticks(y, [label(k) for k in z.index])
    bx.invert_yaxis()
    bx.set_xlim(0, max(z.total) * 1.45)
    for i, (k, row) in enumerate(z.iterrows()):
        s = (
            f"{row.passed:,} / {row.total:,}"
            if k != "abstain"
            else f"{row.total:,} unassigned"
        )
        bx.text(
            row.total + max(z.total) * 0.025,
            i,
            s,
            va="center",
            fontsize=10,
            weight="bold",
        )
    bx.set_xlabel(
        "Held-out successes (teal) within assignments made during development (grey)"
    )
    bx.set_title(note, loc="left", fontsize=10, color=grey, pad=10)
    bx.tick_params(length=0)
    return fig, z


def show(topic, d, out, display=True):
    d = Path(d)
    out = Path(out)
    a = d / "audit"
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True, parents=True)
    plan = read(out / "plan.json") if (out / "plan.json").exists() else None
    cfg = plan["config"] if plan else {}
    source = read(d / "source.json")
    warning = (
        "SYNTHETIC  /  SOFTWARE TEST"
        if source["kind"] == "demo"
        else ("PILOT  /  LIMITED PANEL" if cfg.get("limit") else "")
    )

    def get(f):
        return pd.read_csv(f)

    if topic == "breadth":
        from .panels import breadth

        result_panel = breadth(d)
        if result_panel is None:
            return
        fig, data = result_panel
    elif topic == "inventory":
        data = get(a / "inventory.csv").sort_values("rows")
        fig, ax = plt.subplots(figsize=(8, 2 + len(data) * 0.28), layout="constrained")
        for k, sub in data.groupby("platform"):
            ax.barh(sub.cohort, sub.rows, label=k)
        ax.legend(frameon=False)
        ax.set_xlabel("Paired rows before donor grouping")
        ax.set_title("Cohort size and assay", loc="left", weight="bold")
    elif topic in ("genes", "proteins", "patients", "samples"):
        data = pd.read_csv(a / (topic + "_overlap.csv"), index_col=0)
        if topic == "patients":
            missing = get(a / "inventory.csv").query("missing_patient > 0").cohort
            data.loc[missing, :] = np.nan
            data.loc[:, missing] = np.nan
        fig = heat(data, "Shared " + topic + "  /  blank = incomplete identity map")
    elif topic in ("normalization", "ranking", "batch"):
        m, x, y, g, p = arrays(d)
        s = plan["splits"][0]
        tr = s["train"]
        te = s["test"]
        if topic == "batch":
            fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
            records = []
            for ax, norm in zip(axs, ["raw", "rank"]):
                u, v, _, _ = normalize(x, m, tr, te, norm, cfg["min_fraction"])
                pc = PCA(n_components=2, random_state=42).fit(u)
                coord = pc.transform(np.vstack([u, v]))
                labs = m.loc[tr + te, "cohort"].to_numpy()
                for k in pd.unique(labs):
                    mask = labs == k
                    ax.scatter(*coord[mask].T, s=10, alpha=0.6, label=k)
                ax.set(title=norm.upper(), xlabel="PC1", ylabel="PC2")
                records.append(
                    pd.DataFrame(
                        dict(PC1=coord[:, 0], PC2=coord[:, 1], cohort=labs, norm=norm)
                    )
                )
            axs[-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1))
            data = pd.concat(records)
        else:
            fig, axs = plt.subplots(2, 2, figsize=(8.7, 5.1), layout="constrained")
            records = []
            for ax, norm in zip(
                axs.flat,
                (
                    ["raw", "z", "rank", "q50"]
                    if topic == "normalization"
                    else ["rank", "q10", "q20", "q50"]
                ),
            ):
                u, v, _, _ = normalize(x, m, tr, te, norm, cfg["min_fraction"])
                bins = np.linspace(
                    min(u.min(), v.min()), max(u.max(), v.max()) + 1e-5, 51
                )
                for k, arr in [("Source", u), ("Held out", v)]:
                    freq, _ = np.histogram(arr, bins)
                    freq = freq / arr.size
                    ax.stairs(freq, bins, label=k, lw=1.5)
                    records.extend(
                        [
                            dict(norm=norm, group=k, left=l, right=r, fraction=f)
                            for l, r, f in zip(bins, bins[1:], freq)
                        ]
                    )
                ax.set_title(norm.upper(), loc="left", weight="bold")
                ax.set_ylabel("Fraction of values")
            axs[0, 0].legend(frameon=False)
            data = pd.DataFrame(records)
    elif topic == "cascade":
        if not (out / "cascade.csv").exists():
            print("No locked cascade available for this run.")
            return
        q = get(out / "cascade.csv")
        first = q[q.norm.eq("z")].iloc[0] if q.norm.eq("z").any() else q.iloc[0]
        data = q[
            (q.id == first.id)
            & (q.norm == first.norm)
            & (q.status == first.status)
            & (q.cohort == first.cohort)
        ]
        fig, _ = cascade(
            data,
            f"{first.cohort}   /   {first.status}   /   {first.norm}   /   Pearson r ≥ {cfg['threshold']:.2f}",
        )
    elif topic == "interactions":
        if not (out / "contrasts.csv").exists():
            print("Run contrast on a LOCO plan with ElasticNet.")
            return
        data = get(out / "contrasts.csv").query("cohort=='macro'")
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.axvline(0, color=grey, ls="--", lw=1)
        ax.hlines(np.arange(len(data)), data.lo, data.hi, color=teal)
        ax.scatter(data.pp, np.arange(len(data)), color=ink)
        ax.set_yticks(np.arange(len(data)), data.status + " · " + data.contrast)
        ax.set_xlabel(
            "Δ sufficiency, percentage points  /  donor bootstrap 95% interval"
        )
    elif topic == "timing":
        data = get(out / "timing.csv")
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for name, z in data.groupby("model"):
            ax.scatter(z.id, z.seconds, label=name, s=18)
        ax.set(xlabel="Task", ylabel="Elapsed seconds")
        ax.legend(frameon=False, fontsize=7)
    else:
        if not (out / "summary.csv").exists():
            print("Run score first.")
            return
        df = get(out / "summary.csv")
        experiments = {
            "ccle": ["ccle"],
            "published": ["published"],
            "dream": ["published"],
            "xu": ["xu", "xu_grouped"],
            "transfer": ["transfer"],
            "loco": ["loco"],
            "tissue": ["tissue"],
            "platform": ["platform"],
            "curves": ["curve"],
            "external": ["confirm"],
            "all": ["all"],
            "health": ["confirm"],
        }
        methods = {
            "partners": ["corum", "string200", "string800", "random800", "en"],
            "neural": ["mlp", "deep", "t2p", "en"],
            "sct": ["sct", "sct0", "linear", "en"],
            "dream": ["dream", "en"],
            "glioma": ["t2p", "en", "dream"],
        }
        if topic in experiments:
            df = df[df.experiment.isin(experiments[topic])]
        if topic in methods:
            df = df[df.model.isin(methods[topic])]
        if topic == "glioma":
            df = df[df.cohort.str.contains("BRAIN|KNCC|GBM|GLIOM")]
        if topic == "health":
            df = df[df.cohort.str.contains("GTEX|SANGER", case=False)]
        if topic == "external":
            df = df[df.cohort.str.contains("APOLLO")]
        if topic == "dream":
            df = df[df.fold.astype(str).str.contains("dream", case=False)]
        if topic == "integration" and df.aggregation.nunique() < 2:
            df = df.iloc[:0]
        if topic == "negative" and "mixed" not in set(df.arm):
            df = df.iloc[:0]
        if topic in ("neural", "sct", "partners") and not set(
            methods[topic][:-1] if topic != "sct" else ["sct", "sct0"]
        ) & set(df.model):
            df = df.iloc[:0]
        if df.empty:
            print("Not evaluated in this run:", topic, "— no estimates plotted.")
            return
        data = df.copy()
        if topic == "curves":
            fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
            for k, z in df.groupby(["arm", "model", "norm", "aggregation", "status"]):
                w = z.groupby("size").sufficiency.mean()
                ax.plot(w.index, w * 100, marker="o", label=" / ".join(k))
            ax.set(xlabel="Training donors", ylabel="Sufficiency (%)")
            ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1))
        else:
            field = {
                "coverage": "coverage",
                "constant": "constant",
                "overview": "sufficiency",
                "negative": "sufficiency",
                "integration": "sufficiency",
            }.get(topic, "median_pcc")
            df = df.copy()
            df["series"] = (
                df.model + " · " + df.norm + " · " + df.arm + " · " + df.aggregation
            )
            df["study"] = df.cohort + " / " + df.status + " / " + df.experiment
            if topic == "negative":
                df["series"] = df.model + " · " + df.norm + " · " + df.aggregation
                z = df.pivot_table(
                    index=["study", "series", "fold"], columns="arm", values=field
                )
                if not {"mixed", "clinical"} <= set(z):
                    print("Missing paired source arms")
                    return
                q = (
                    100
                    * (z.mixed - z.clinical)
                    .groupby(["study", "series"])
                    .mean()
                    .unstack()
                )
                data = q.copy()
            else:
                q = df.pivot_table(index="study", columns="series", values=field)
            if q.empty:
                print("No eligible observations.")
                return
            if len(q.columns) > 20:
                print("Showing first 20 series. Full table exported.")
                q = q.iloc[:, :20]
            fig = heat(
                q,
                ("Mixed minus clinical (pp) · " if topic == "negative" else "")
                + field.replace("_", " ")
                + "  /  mean across folds",
                field != "constant",
            )
    data.to_csv(figdir / (topic + ".csv"), index=True)
    if warning:
        fig.suptitle(warning, color=red, fontsize=11, fontweight="bold")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(figdir / (topic + "." + ext), dpi=320)
    if display:
        from IPython.display import display as view, Image

        view(Image(filename=str(figdir / (topic + ".png")), width=850))
        view(data.head(12))
    plt.close(fig)
