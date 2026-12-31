"""Public data only. Files with missing access or unreviewed joins never become cohorts."""

from .io import *
import requests, tarfile, zipfile, itertools
from urllib.parse import urlparse
import time

EBI = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/733/S-BSST733/Files/"
GDC = "https://api.gdc.cancer.gov/"
XU = "https://raw.githubusercontent.com/xuwenjian85/GeneExpressPredProtein/master/liver_318_2019_tmt_"
SRC = {
    "xu": (
        "upload_raw.tar.gz",
        EBI + "upload_raw.tar.gz",
        "94cc45f2f86d368fd6afac8879b3af639393a67fb382536d11b2d401d802907b",
    ),
    "tables": (
        "Table0_S1-S8_Combined20220114.xlsx",
        EBI + "Table0_S1-S8_Combined20220114.xlsx",
        "5e850ae3d9f7ece57a5705e619b093cd8be3bba1e16d383f31b4422061bbc9ef",
    ),
    "example_x": (
        "X.tsv",
        XU + "X.tsv",
        "5ac310f21abeb0b21bdca0935de28ed9740e197ca002f05b6435b7104c776710",
    ),
    "example_y": (
        "Y.tsv",
        XU + "Y.tsv",
        "df38f306ff7d913dc4b303bd16b6b37faa57e9d891bf2d5eac96321b322518f9",
    ),
    "ccle_x": (
        "CCLE20Q2.csv",
        "https://api.figshare.com/v2/file/download/25797014",
        "35db240c811452026c0b469edb33966a8be469e268e23ab3a8ab92a3c07dda34",
    ),
    "ccle_y": (
        "CCLE_TMT.xlsx",
        "https://gygi.hms.harvard.edu/data/ccle/Table_S2_Protein_Quant_Normalized.xlsx",
        "a0ec29ad609d309d884852c268e3382ea6b38bca171af2cf59e4f38a518d21ff",
    ),
    "ccle_meta": (
        "CCLE_samples.csv",
        "https://api.figshare.com/v2/file/download/25494443",
        "4c106b90c48d753aa0a963edbc18ca8a3392331e5a7952369cca57ea97f3261d",
    ),
    "string": (
        "string.txt.gz",
        "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
        "3e22f32572211aa341d5b4bd08d30c32e693e294603202120936872f87719d4f",
    ),
    "string_map": (
        "string_map.txt.gz",
        "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
        "144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c",
    ),
    "corum": (
        "corum.gmt",
        "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=CORUM",
        "",
    ),
}


def fetch(d, name, url, expected="", md5="", record_url=None):
    check(
        url.startswith("https://") and Path(name).name == name and ".." not in name,
        "Use HTTPS and a basename",
    )
    d.mkdir(exist_ok=True, parents=True)
    f = d / name
    t = d / (name + ".part")
    rec = d / (name + ".json")
    if not f.exists():
        for trial in range(3):
            try:
                with requests.get(url, stream=True, timeout=(30, 180)) as res:
                    res.raise_for_status()
                    check(
                        "html" not in res.headers.get("Content-Type", "").lower()
                        and res.url.startswith("https://"),
                        "Unexpected response",
                    )
                    with t.open("wb") as h:
                        for chunk in res.iter_content(2**20):
                            h.write(chunk)
                break
            except requests.RequestException:
                if trial == 2:
                    raise
                time.sleep(2**trial)
    a = f if f.exists() else t
    digest = sha(a)
    if rec.exists():
        check(
            read(rec)["sha256"] == digest and read(rec)["url"] == (record_url or url),
            "Provenance mismatch",
        )
    if expected:
        check(digest == expected, "Invalid SHA-256 " + name)
    if md5:
        with open(a, "rb") as h:
            check(hashlib.file_digest(h, "md5").hexdigest() == md5, "MD5 mismatch")
    with open(a, "rb") as h:
        head = h.read(256).lower()
        check(
            head and b"<html" not in head and b"<!doctype" not in head,
            "Invalid content",
        )
    if name.endswith((".zip", ".xlsx")):
        check(zipfile.is_zipfile(a), name)
    if name.endswith(".gz"):
        check(head.startswith(b"\x1f\x8b"), name)
    if a != f:
        a.replace(f)
    save(
        rec,
        dict(
            url=record_url or url,
            sha256=digest,
            bytes=f.stat().st_size,
            reference_checksum=bool(expected or md5),
        ),
    )
    print(name, digest)
    return f


def unpack(f):
    with tarfile.open(f, "r|gz") as arc:
        for a in arc:
            p = Path(a.name)
            if not a.isfile() or not (
                re.fullmatch(r"(?i)(rna|protein)_matrix_\d+row\d+col.txt", p.name)
                or p.name == "rows_metadata.csv"
            ):
                continue
            check(
                len(p.parts) == 3
                and p.parts[0] == "upload_raw"
                and re.fullmatch("[a-zA-Z0-9_-]+", p.parts[1]),
                a.name,
            )
            dest = f.parent / p
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".tmp")
            with open(temp, "wb") as h:
                shutil.copyfileobj(arc.extractfile(a), h)
            temp.replace(dest)
    check(
        len(list((f.parent / "upload_raw").glob("*/*matrix*txt"))) >= 40,
        "Incomplete archive",
    )


def refs(f):
    import openpyxl

    book = openpyxl.load_workbook(f, read_only=True, data_only=True)
    v = list(book["TableS4"].values)
    out = []
    for r in v[3:]:
        for j in range(1, len(r)):
            out.append([r[0], v[0][1 + 16 * ((j - 1) // 16)], v[1][j], r[j]])
    z = pd.DataFrame(out, columns=["study", "metric", "model", "value"])
    sizes = pd.DataFrame(list(book["TableS6"].values)[1:]).iloc[:, [0, 7]]
    sizes.columns = ["study", "paired_rows"]
    ref = pd.read_csv(ROOT / "configs/reference_v2.csv")[["cohort", "paired_rows"]]
    joined = z.merge(
        sizes.merge(ref, on="paired_rows", validate="one_to_one"),
        on="study",
        validate="many_to_one",
    )
    check(joined.cohort.nunique() == 20, "Xu table schema changed")
    joined.to_csv(f.parent / "Xu_TableS4.csv", index=False)
    book.close()


def gdc(d, project, download):
    check(
        project in ["APOLLO-LUAD", "APOLLO-OV", "TCGA-BRCA", "TCGA-OV"],
        "Unknown project",
    )
    q = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": a, "value": [b]}}
            for a, b in [
                ("cases.project.project_id", project),
                ("access", "open"),
                ("analysis.workflow_type", "STAR - Counts"),
                ("data_type", "Gene Expression Quantification"),
            ]
        ],
    }
    params = dict(
        filters=json.dumps(q),
        size=2000,
        fields="file_id,file_name,md5sum,cases.submitter_id,cases.samples.submitter_id,cases.samples.sample_type,cases.samples.portions.analytes.aliquots.submitter_id",
    )
    r = requests.get(GDC + "files", params=params, timeout=120)
    r.raise_for_status()
    out = r.json()["data"]
    save(d / project / "files.json", out)
    check(
        0 < len(out["hits"]) == out["pagination"]["total"],
        "Empty or paginated GDC query",
    )
    rows = []
    for a in out["hits"]:
        rows.append(
            [a["file_id"], a["file_name"], a["md5sum"], json.dumps(a.get("cases"))]
        )
        if project == "APOLLO-OV" and "_whole_RNA" not in json.dumps(a.get("cases")):
            continue
        if download:
            url = GDC + "data/" + a["file_id"]
            try:
                fetch(d / project, a["file_name"], url, md5=a["md5sum"])
            except requests.RequestException:
                fetch(
                    d / project,
                    a["file_name"],
                    url + "?attachment=true",
                    md5=a["md5sum"],
                    record_url=url,
                )
    pd.DataFrame(rows, columns=["id", "file", "md5", "case_metadata"]).to_csv(
        d / project / "manifest.csv", index=False
    )


def acquire(d, items, download=False, manifest=None):
    if manifest:
        for row in table(manifest).itertuples():
            check(
                re.fullmatch("[a-f0-9]{64}", row.sha256),
                "Require SHA-256 for custom files",
            )
            fetch(d, row.name, row.url, row.sha256)
    for item in items:
        if item.startswith(("APOLLO-", "TCGA-")):
            gdc(d, item, download)
            continue
        if item.startswith("PXD"):
            r = requests.get(
                "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/" + item + "/files",
                params={"pageSize": 100, "page": 0},
                timeout=90,
            )
            r.raise_for_status()
            save(d / (item + ".json"), r.json())
            continue
        if item.startswith("PDC"):
            check(re.fullmatch("PDC[0-9]{6}", item), "PDC ID")
            q = (
                '{filesPerStudy(pdc_study_id:"'
                + item
                + '" data_category:"Protein Assembly" offset:0 limit:100){file_id file_name file_size file_location md5sum signedUrl{url}}}'
            )
            r = requests.post(
                "https://proteomic.datacommons.cancer.gov/graphql",
                json={"query": q},
                timeout=120,
            )
            r.raise_for_status()
            j = r.json()
            files = j["data"]["filesPerStudy"]
            check(
                len(files) > 0 and all(z["file_id"] for z in files),
                "Missing PDC assemblies",
            )
            save(
                d / item / "manifest.json",
                [{k: v for k, v in a.items() if k != "signedUrl"} for a in files],
            )
            for a in files:
                if download and a["file_name"].endswith(
                    (".sample.txt", ".summary.tsv", ".label.txt", ".tmt11.tsv")
                ):
                    link = a["signedUrl"]["url"]
                    f = d / item / a["file_name"]
                    if (
                        f.is_file()
                        and hashlib.md5(f.read_bytes()).hexdigest() == a["md5sum"]
                    ):
                        continue
                    fetch(
                        d / item,
                        a["file_name"],
                        link,
                        md5=a["md5sum"],
                        record_url="PDC:" + a["file_id"],
                    )
            continue
        f = fetch(d, *SRC[item])
        if item == "xu":
            unpack(f)
        if item == "tables":
            refs(f)


def edges(src, d):
    genes = set(read(d / "rna.json"))
    targets = set(read(d / "protein.json"))
    out = []
    if (src / "corum.gmt").exists():
        for line in (src / "corum.gmt").read_text(encoding="utf8").splitlines():
            name, _, *subunits = line.split("\t")
            if "(human)" not in name:
                continue
            g = {k.strip().split(",")[0] for k in subunits}
            out.extend(
                (a, b, 1000, "CORUM") for a in targets & g for b in genes & g if a != b
            )
    if (src / "corum.zip").exists():
        z = zipfile.ZipFile(src / "corum.zip")
        tab = pd.read_csv(
            z.open(next(n for n in z.namelist() if n.endswith("allComplexes.txt"))),
            sep="\t",
            encoding="latin1",
        )
        for group in tab.loc[tab.Organism == "Human", "subunits(Gene name)"].dropna():
            g = set(group.split(";"))
            out.extend(
                (a, b, 1000, "CORUM") for a in targets & g for b in genes & g if a != b
            )
    if (src / "string.txt.gz").exists():
        tab = pd.read_csv(src / "string_map.txt.gz", sep="\t")
        mp = dict(zip(tab.iloc[:, 0], tab.preferred_name))
        for z in pd.read_csv(src / "string.txt.gz", sep=" ", chunksize=250000):
            z = z[z.combined_score >= 200]
            a = z.protein1.map(mp)
            b = z.protein2.map(mp)
            w = a.isin(targets) & b.isin(genes) & (a != b)
            out.extend(zip(a[w], b[w], z.combined_score[w], ["STRING"] * int(w.sum())))
    check(out, "No partner data mapped")
    pd.DataFrame(out, columns=["target", "partner", "score", "db"]).groupby(
        ["target", "partner", "db"], as_index=False
    ).score.max().to_csv(d / "edges.csv", index=False)


def apollo(src, out, metadata_only=False):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    config = []
    for project, pdc, organ in [
        ("APOLLO-LUAD", "PDC000434", "LUNG"),
        ("APOLLO-OV", "PDC000585", "OVARY"),
    ]:
        hits = read(src / project / "files.json")["hits"]
        selected = {}
        for a in hits:
            cases = a["cases"]
            check(len(cases) == 1, "Ambiguous GDC case")
            if project == "APOLLO-OV" and "_whole_RNA" not in json.dumps(cases):
                continue
            case = cases[0]["submitter_id"]
            check(case not in selected, "Duplicate whole-tumor sample")
            selected[case] = a
        (f,) = (src / pdc).glob("*.tmt11.tsv")
        names = list(pd.read_csv(f, sep="\t", nrows=0).columns)
        cols = [k for k in names if k.endswith(" Log Ratio") and "Unshared" not in k]
        ids = [k.split(" ")[0].split(":")[0] for k in cols]
        keep = {k: v for k, v in zip(ids, cols) if k in selected}
        check(
            len(keep) == len(selected) and all(ids.count(k) == 1 for k in keep),
            "Unmatched or repeated proteome ID",
        )
        summary.append(
            dict(
                project=project,
                pdc=pdc,
                gdc_files=len(hits),
                whole=len(selected),
                protein_channels=len(ids),
                pairs=len(keep),
                excluded=len(ids) - len(keep),
            )
        )
        if metadata_only:
            continue
        # Only channel identities are checked before the final test. No validation outcomes are scored.
        ys = (
            pd.read_csv(f, sep="\t", usecols=["Gene", *keep.values()])
            .dropna(subset=["Gene"])
            .set_index("Gene")
        )
        ys = ys.loc[:, list(keep.values())].apply(pd.to_numeric, errors="raise")
        ys.columns = list(keep)
        ys = ys.groupby(level=0).mean().T
        xs = {}
        for k in keep:
            a = selected[k]
            file = src / project / a["file_name"]
            check(
                hashlib.md5(file.read_bytes()).hexdigest() == a["md5sum"],
                "GDC digest " + str(file),
            )
            z = pd.read_csv(
                file, sep="\t", comment="#", usecols=["gene_name", "tpm_unstranded"]
            )
            xs[k] = z.groupby("gene_name")["tpm_unstranded"].sum(min_count=1)
        for suffix, df in [("rna", pd.DataFrame(xs).T), ("protein", ys)]:
            df.to_csv(out / (project + "_" + suffix + ".tsv.gz"), sep="\t")
        config.append(
            dict(
                name=project,
                role="confirm",
                platform="TMT",
                unit="linear",
                tissue=organ,
                rna=project + "_rna.tsv.gz",
                protein=project + "_protein.tsv.gz",
            )
        )
    pd.DataFrame(summary).to_csv(out / "matching.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    if not metadata_only:
        save(out / "cohorts.json", config)
