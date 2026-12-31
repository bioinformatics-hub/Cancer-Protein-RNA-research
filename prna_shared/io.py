"""Standardize only identifiers at import. Never estimate model parameters here."""

from pathlib import Path
import numpy as np, pandas as pd, csv, json, hashlib, re, os, sys, shutil
import joblib

ROOT = Path(__file__).resolve().parents[1]


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def save(f, x):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    t = f.with_suffix(".tmp" + str(os.getpid()))
    t.write_text(
        json.dumps(x, indent=2, sort_keys=True, allow_nan=False), encoding="utf8"
    )
    t.replace(f)


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def table(f):
    return pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def tissue(name):
    for s, t in [
        ("PEDBRAIN", "BRAIN"),
        ("ENDOMET", "ENDOMETRIUM"),
        ("PANCREA", "PANCREAS"),
        ("APOLLO-LUAD", "LUNG"),
        ("APOLLO-OV", "OVARY"),
        ("KNCC", "BRAIN"),
        ("BREAST", "BREAST"),
        ("LUNG", "LUNG"),
    ]:
        if name.startswith(s):
            return t
    return name.split("_")[0]


def localpaths():
    config = (
        read(ROOT / "prna.local.json") if (ROOT / "prna.local.json").exists() else {}
    )

    def get(key, default):
        return ROOT / config.get(key, default)

    d = ROOT / "04. ccle_res_analysis/data"
    v = get("out", "revision_runs/v2")
    return (
        get("rna", d / "transcriptomics_filtered.joblib"),
        get("prot", d / "proteomics_matched.joblib"),
        v,
        get("raw", "05. validation/data/Collection_A"),
        get("patients", v / "patients.csv"),
    )


def frame(f, transpose=False):
    f = Path(f)
    sep = "," if f.name.endswith((".csv", ".csv.gz")) else "\t"
    import gzip

    with (gzip.open if f.suffix == ".gz" else open)(f, "rt", encoding="utf-8-sig") as h:
        ids = next(csv.reader(h, delimiter=sep))[1:]
    check(all(v.strip() for v in ids) and len(ids) == len(set(ids)), f"Bad header {f}")
    a = pd.read_csv(f, sep=sep, dtype=str, keep_default_na=False)
    a = (
        a.set_index(a.columns[0])
        .replace(["", "NA", "NaN", "nan", "N/A"], np.nan)
        .astype("float32")
    )
    return a.T if transpose else a


def cleaned(a, aliases):
    a = a.copy()
    a.index = a.index.astype(str).str.strip()
    a.columns = [aliases.get(str(i).strip(), str(i).strip()) for i in a.columns]
    for k in (a.index, a.columns):
        check(
            k.is_unique and all(k) and "nan" not in k,
            "Duplicate, ambiguous or empty IDs. Resolve mapping before fitting.",
        )
    check(not np.isinf(a.to_numpy()).any(), "Infinite values")
    return a.astype("float32")


def prepare(dst, kind="local", extra=None, raw=None, rebuilt=None):
    dst = Path(dst)
    dst.mkdir(exist_ok=False, parents=True)
    X = []
    Y = []
    M = []
    provenance = {}
    counts = []

    def track(f):
        f = Path(f)
        provenance[str(f.name) + "_" + str(len(provenance))] = sha(f)
        return f

    def add(
        name,
        plat,
        role,
        x,
        y,
        unit="unknown",
        tiss=None,
        sid=None,
        pre="unknown",
        aliases=None,
    ):
        check(
            re.fullmatch("[a-zA-Z0-9._-]+", name)
            and name not in [z.cohort.iloc[0] for z in M],
            name,
        )
        x = cleaned(x, aliases or {})
        y = cleaned(y, aliases or {})
        common = x.index.intersection(y.index, sort=False)
        counts.append(
            dict(
                cohort=name,
                rna_only=len(x) - len(common),
                protein_only=len(y) - len(common),
                paired=len(common),
                order_same=x.index.equals(y.index),
            )
        )
        check(
            len(common) >= 3 and len(x) == len(y) == len(common),
            f"Unpaired rows {counts[-1]}",
        )
        x = x.loc[common]
        y = y.loc[common]
        m = pd.DataFrame(
            dict(
                cohort=name,
                platform=plat,
                role=role,
                sample_id=common if sid is None else list(sid),
                analysis_id=common,
                tissue=tiss or tissue(name),
                unit=unit,
                pretraining=pre,
                patient_id="",
                status="",
                reviewed="no",
            )
        )
        if role == "cell":
            m["status"] = "cell"
            m["tissue"] = ""
            m["patient_id"] = m.sample_id
        if kind == "ccle":
            m["reviewed"] = "yes"
        if kind == "demo":
            m["patient_id"] = name + "_" + m.sample_id
            m["status"] = "cell" if role == "cell" else "tumor"
            m["reviewed"] = "yes"
            if role == "cell":
                m["tissue"] = np.resize(["LUNG", "BRAIN", "BREAST", "COLON"], len(m))
        M.append(m)
        X.append(x)
        Y.append(y)

    if kind in ("local", "ccle"):
        r, p, v, raw0, patients = localpaths()
        if rebuilt:
            r = rebuilt / "transcriptomics_filtered.joblib"
            p = rebuilt / "proteomics_matched.joblib"
            v = rebuilt
            patients = rebuilt / "patients.csv"
        x, y = [joblib.load(track(f)) for f in [r, p]]
        check(
            x.index.equals(y.index)
            and x.shape == (369, 22614)
            and y.shape == (369, 5113),
            "Check CCLE order and dimensions",
        )
        if (v / "split.json").exists():
            split = read(track(v / "split.json"))
            idx = np.random.RandomState(42).permutation(369)
            check(
                all(
                    list(x.index[idx[z]].astype(str)) == split[k]
                    for k, z in [("test", slice(74)), ("train", slice(74, None))]
                ),
                "Split differs from v2",
            )
            check(
                sha(r) == split["rna"] and sha(p) == split["prot"],
                "CCLE files changed since v2",
            )
        add("CCLE", "TMT", "cell", x, y, "log", pre="possible")
        if kind == "local":
            if raw is None and (v / "native.joblib").exists():
                native = track(v / "native.joblib")
                check(
                    sha(native) == (v / "native.sha256").read_text().strip(),
                    "native digest mismatch",
                )
                data = joblib.load(native)
            else:
                sys.path.insert(0, str(ROOT / "06. sctranslator/src"))
                import extval_core as xc

                data = xc.load_external(None, raw or raw0)
                for cs in xc.GROUPS.values():
                    for k in cs:
                        for assay in ["RNA", "protein"]:
                            track(xc._find(raw or raw0, k, assay))
            for plat, d in data.items():
                for name in pd.unique(d["cohort"]):
                    ix = np.asarray(d["cohort"] == name)
                    x, y = [
                        d[k].loc[ix].dropna(axis=1, how="all") for k in ("rna", "prot")
                    ]
                    add(
                        name,
                        plat,
                        "clinical",
                        x,
                        y,
                        sid=np.asarray(d["sample_id"])[ix],
                        pre=(
                            "seen"
                            if name
                            in "BREAST2020 PEDBRAIN_2020 LUNG_VAL LUNG2021 BRAIN_2021 PANCREA2021 ENDOMET_VAL".split()
                            else (
                                "tcga_rna"
                                if name in ["COLON", "BREAST_2016", "OVARY_2016"]
                                else "unknown"
                            )
                        ),
                    )
            check(len(M) == 21, "Expected all 20 Xu cohorts")
    elif kind == "demo":
        g = np.random.default_rng(42)
        genes = [f"G{i:03}" for i in range(32)]
        b = g.normal(size=(4, 10))
        for i, (name, plat) in enumerate(
            [
                ("CCLE", "TMT"),
                ("LUNG_1", "TMT"),
                ("LUNG_2", "TMT"),
                ("BRAIN_1", "TMT"),
                ("BREAST_1", "TMT"),
                ("COLON", "LabelFree"),
                ("OVARY_2016", "iTRAQ"),
                ("APOLLO-LUAD", "TMT"),
            ]
        ):
            n = 100 if i == 0 else 44
            ids = [name + str(j) for j in range(n)]
            x = g.normal(size=(n, len(genes)))
            y = x[:, :10] + g.normal(0, 0.58, (n, 10))
            y[:, 4:8] += x[:, 12:16] @ b[:, 4:8]
            y[:, -1] = g.normal(size=n)
            if i:
                y[g.random(y.shape) < 0.055] = np.nan
            add(
                name,
                plat,
                "cell" if i == 0 else ("confirm" if i == 7 else "clinical"),
                pd.DataFrame(
                    x[:, : 32 - i % 3] * (1 + i / 3) + i,
                    index=ids,
                    columns=genes[: 32 - i % 3],
                ),
                pd.DataFrame(y, index=ids, columns=genes[:10]),
                "log",
            )
        pd.DataFrame(
            [
                (genes[i], genes[j], 900, db)
                for i in range(10)
                for j in range(12, 16)
                for db in ["CORUM", "STRING"]
            ],
            columns=["target", "partner", "score", "db"],
        ).to_csv(dst / "edges.csv", index=False)
    if extra:
        f = track(extra)
        for z in read(f):

            def load(k):
                return frame(track(f.parent / z[k]), z.get("transpose", False))

            aliases = {}
            if "aliases" in z:
                a = table(track(f.parent / z["aliases"]))
                check(a.source.is_unique, "Ambiguous alias")
                aliases = dict(zip(a.source, a.symbol))
            check(
                z["role"]
                in [
                    "reference_train",
                    "reference_test",
                    "confirm",
                    "clinical",
                    "exploratory",
                ],
                "Unsupported extra cohort role",
            )
            add(
                z["name"],
                z["platform"],
                z["role"],
                load("rna"),
                load("protein"),
                z["unit"],
                z.get("tissue"),
                aliases=aliases,
                pre=z.get("pretraining", "unknown"),
            )
    m = pd.concat(M, ignore_index=True)
    m["protocol"] = m.cohort.map(
        {z["name"]: z.get("protocol", "") for z in read(extra)} if extra else {}
    ).fillna("")
    check(not m.duplicated(["cohort", "sample_id"]).any(), "Duplicate samples")
    if kind == "local" and patients.exists():
        ids = table(patients)
        ix = ["cohort", "sample_id"] if "sample_id" in ids else ["analysis_id"]
        m["patient_id"] = m.merge(
            ids[ix + ["patient_id"]],
            on=ix,
            how="left",
            validate="many_to_one",
            suffixes=("", "_mapped"),
        ).patient_id_mapped.fillna(m.patient_id)
    if kind == "local":
        m.loc[m.role == "cell", "reviewed"] = "yes"
        lookup = ROOT / "revision_runs/pn/public/CCLE_samples.csv"
        if lookup.exists():
            z = table(lookup)
            t = (
                z[z.CCLE_Name.ne("")]
                .drop_duplicates("CCLE_Name", keep=False)
                .set_index("CCLE_Name")
                .lineage.str.upper()
            )
            t = t.replace(
                {
                    "KIDNEY": "RENAL",
                    "CENTRAL_NERVOUS_SYSTEM": "BRAIN",
                    "COLORECTAL": "COLON",
                    "UPPER_AERODIGESTIVE": "HEADNECK",
                    "UTERUS": "ENDOMETRIUM",
                    "GASTRIC": "STOMACH",
                }
            )
            m.loc[m.role == "cell", "tissue"] = (
                m[m.role == "cell"].sample_id.map(t).fillna("")
            )
    m.to_csv(dst / "samples.csv", index=False)
    pd.DataFrame(counts).to_csv(dst / "joins.csv", index=False)
    for stem, items in zip(["rna", "protein"], [X, Y]):
        d = pd.concat(items, ignore_index=True, sort=False)
        np.save(dst / (stem + ".npy"), d.to_numpy("float32"))
        save(dst / (stem + ".json"), list(d.columns))
    save(dst / "source.json", dict(kind=kind, inputs=provenance))
    shutil.copy(dst / "samples.csv", dst / "immutable.csv")
    audit(dst)


def arrays(d):
    m = table(d / "samples.csv")
    original = table(d / "immutable.csv")
    check(
        m[["analysis_id", "sample_id", "cohort", "platform", "role"]].equals(
            original[["analysis_id", "sample_id", "cohort", "platform", "role"]]
        ),
        "Changed matrix order/identity",
    )
    return (
        m,
        *[np.load(d / (k + ".npy"), mmap_mode="r") for k in ("rna", "protein")],
        *[np.array(read(d / (k + ".json"))) for k in ("rna", "protein")],
    )


def audit(d):
    m, x, y, g, p = arrays(d)
    folder = d / "audit"
    folder.mkdir(exist_ok=True)
    summary = []
    sets = {}
    profiles = []
    for k, idx in m.groupby("cohort", sort=False).groups.items():
        a = x[idx]
        b = y[idx]
        u = set(g[np.isfinite(a).any(0)])
        v = set(p[np.isfinite(b).any(0)])
        for i, row in zip(idx, a):
            finite = np.isfinite(row)
            profiles.append(
                [
                    i,
                    hashlib.sha256(
                        g[finite].tobytes() + row[finite].tobytes()
                    ).hexdigest(),
                ]
            )
        ids = lambda s: set(m.loc[idx, s]) - {""}
        sets[k] = [u, v, ids("sample_id"), ids("patient_id")]
        summary.append(
            dict(
                cohort=k,
                platform=m.loc[idx[0], "platform"],
                rows=len(idx),
                genes=len(u),
                proteins=len(v),
                cognate=len(u & v),
                donors=len(ids("patient_id")),
                missing_patient=int((m.loc[idx, "patient_id"] == "").sum()),
                rna_min=float(np.nanmin(a)),
                rna_max=float(np.nanmax(a)),
                constant=int((pd.DataFrame(b).std() == 0).sum()),
                pretraining=m.loc[idx[0], "pretraining"],
            )
        )
    q = pd.DataFrame(summary)
    q.to_csv(folder / "inventory.csv", index=False)
    for j, label in enumerate(["genes", "proteins", "samples", "patients"]):
        f = pd.DataFrame(
            {k: [len(a[j] & b[j]) for b in sets.values()] for k, a in sets.items()},
            index=sets,
        )
        f.to_csv(folder / (label + "_overlap.csv"))
        if j < 2:
            universe = sorted(set.union(*(a[j] for a in sets.values())))
            pd.DataFrame(
                {k: np.isin(universe, list(a[j])).astype(int) for k, a in sets.items()},
                index=universe,
            ).to_csv(folder / (label + "_presence.csv.gz"))
            (folder / (label + "_intersection.txt")).write_text(
                "\n".join(sorted(set.intersection(*(a[j] for a in sets.values()))))
            )
    m["fingerprint"] = pd.Series(dict(profiles))
    m[m.duplicated("fingerprint", False)].to_csv(
        folder / "duplicate_profiles.csv", index=False
    )
    m[(m.patient_id != "") & m.duplicated("patient_id", False)].to_csv(
        folder / "repeated_patients.csv", index=False
    )
    m[m.duplicated("sample_id", False)].to_csv(
        folder / "sample_collisions.csv", index=False
    )
    from .review import panel, annotate

    panel(d)
    annotate(d)
    print(q.to_string(index=False))
    print("Review samples.csv, repeated donors, units and status before planning.")
