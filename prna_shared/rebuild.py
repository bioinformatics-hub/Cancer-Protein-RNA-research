"""Reconstruct the historical CCLE panel from three public input files, never overwrite v2."""

from .io import *


def ccle(src, d):
    from scipy.stats import gaussian_kde
    import openpyxl

    d.mkdir(parents=True, exist_ok=False)
    meta = pd.read_csv(src / "CCLE_samples.csv")
    ids = meta[["DepMap_ID", "CCLE_Name"]].dropna()
    wb = openpyxl.load_workbook(src / "CCLE_TMT.xlsx", read_only=True, data_only=True)
    records = wb.worksheets[1].iter_rows(max_col=600, values_only=True)
    cols = next(records)
    bad = {
        "SW948_LARGE_INTESTINE_TenPx11",
        "CAL120_BREAST_TenPx02",
        "HCT15_LARGE_INTESTINE_TenPx30",
    }
    js = [j for j, k in enumerate(cols) if "_TenPx" in str(k) and k not in bad]
    a = pd.DataFrame(
        [[z[1]] + [z[j] for j in js] for z in records if isinstance(z[1], str)],
        columns=["symbol"] + [cols[j].split("_TenPx")[0] for j in js],
    ).set_index("symbol")
    wb.close()
    a = a.replace("NA", np.nan).astype(float)
    a = a.T.groupby(level=0, sort=False).mean().T

    def process(u):
        if not u.isna().any().any():
            u = u.replace(0, np.nan)
        v = u.dropna(thresh=0.8 * len(u.columns)).groupby(level=0).mean()
        return v.loc[~v.index.str.contains(":")].T

    y = process(a).dropna(axis=1)
    print("Proteome", y.shape, flush=True)
    x = pd.read_csv(
        src / "CCLE20Q2.csv", index_col=0, engine="c", float_precision="high"
    )
    x = x.rename(index=dict(zip(ids.DepMap_ID, ids.CCLE_Name)))
    x.columns = x.columns.str.split(" ").str[0]
    if x.index.has_duplicates:
        x = x.groupby(level=0, sort=False).mean()
    x = process(x.T).dropna().dropna(axis=1)
    keep = y.index.intersection(x.index, sort=False)
    x = x.loc[keep]
    y = y.loc[keep]

    def cutoff(u):
        r = np.linspace(u.min(), u.max(), 1000)
        v = gaussian_kde(u)(r)
        return float(r[1:-1][(v[1:-1] < v[2:]) & (v[1:-1] < v[:-2])][0])

    mu, s = x.mean(), x.std()
    lo, sd = cutoff(mu), cutoff(s)
    panel = x.loc[:, (mu >= lo) | (s >= sd)]
    print(
        "Matched",
        x.shape,
        y.shape,
        panel.shape,
        lo,
        sd,
        len(panel.columns.intersection(y.columns)),
        flush=True,
    )
    for name, df in [
        ("transcriptomics_matched", x),
        ("transcriptomics_filtered", panel),
        ("proteomics_matched", y),
    ]:
        joblib.dump(df, d / (name + ".joblib"))
    save(
        d / "rebuild.json",
        dict(
            mean_cut=lo,
            sd_cut=sd,
            matched=len(keep),
            rna=panel.shape[1],
            prot=y.shape[1],
            cognate=len(panel.columns.intersection(y.columns)),
        ),
    )
    check(
        panel.shape == (369, 22614) and y.shape == (369, 5113),
        "Public version differs. Do not mix with local v2",
    )
