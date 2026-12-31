"""Apply a reviewed donor/assay map in a new directory without changing input rows."""

from .io import *


def metadata(d, manifest, dest):
    m, *_ = arrays(d)
    f = table(manifest)
    keys = ["cohort", "sample_id"]
    fields = ["patient_id", "status", "unit", "tissue", "reviewed", "pretraining"]
    check(
        set(keys + fields).issubset(f.columns),
        "Use audit/patient_candidates.csv as template",
    )
    check(not f.duplicated(keys).any(), "Duplicate review key")
    for k in keys + fields:
        check(f[k].str.strip().eq(f[k]).all(), "Whitespace in " + k)
    lookup = f.set_index(keys)
    i = m.set_index(keys)
    check(not len(lookup.index.difference(i.index)), "Unknown sample ID")
    check(
        not len(
            i.index[m.role.ne("cell") & m.role.ne("confirm")].difference(lookup.index)
        ),
        "Missing development rows",
    )
    idx = i.index.get_indexer(lookup.index)
    m.loc[idx, fields] = lookup[fields].values
    primary = m.role.ne("confirm")
    check(m.loc[primary, "reviewed"].eq("yes").all(), "Review clinical metadata first")
    check(m.loc[primary, "patient_id"].ne("").all(), "Unresolved donor")
    check(
        m.loc[m.role == "cell", "status"].eq("cell").all()
        and m.loc[m.role != "cell", "status"].ne("cell").all(),
        "Invalid cell labels",
    )
    check(
        m.loc[primary, "unit"].isin(["log", "linear", "centered"]).all(),
        "Unresolved units",
    )
    check(
        m.loc[primary, "tissue"].ne("").all()
        and m.loc[primary, "tissue"].str.upper().eq(m.loc[primary, "tissue"]).all(),
        "Resolve tissue codes",
    )
    check(
        m[primary & m.role.ne("cell")].groupby("cohort").tissue.nunique().le(1).all(),
        "Split multi-tissue cohorts before use",
    )
    check(not dest.exists(), "Reviewed directory exists")
    shutil.copytree(d, dest, ignore=shutil.ignore_patterns("audit"))
    m.to_csv(dest / "samples.csv", index=False)
    save(
        dest / "review.json",
        {"map_sha256": sha(manifest), "previous": sha(d / "samples.csv")},
    )
    audit(dest)
