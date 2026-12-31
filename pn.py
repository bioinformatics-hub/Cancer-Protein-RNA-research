"""One CLI for stages 07 and 08. All paths relative to repository root."""

from prna_shared.cluster import *
from prna_shared.acquire import acquire, edges, apollo
from prna_shared.inference import contrasts, export
import argparse


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices="fetch rebuild apollo prepare audit metadata compare boxes split-figure v2 partners sct plan run score contrast figures notebooks pack submit collect check export".split(),
    )
    for k, v in dict(
        data="revision_runs/pn/input",
        out="revision_runs/pn/pilot",
        src="revision_runs/pn/public",
        dest="revision_runs/pn/bundles",
        config="configs/pilot.json",
        extra=None,
        raw=None,
        rebuilt=None,
        wave=None,
        manifest=None,
        checkpoint=None,
        upstream=None,
    ).items():
        parser.add_argument("--" + k, type=Path, default=Path(v) if v else None)
    parser.add_argument(
        "--kind", choices=["local", "demo", "extra", "ccle"], default="local"
    )
    parser.add_argument("--items", nargs="*", default=[])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--topics", nargs="*")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--index", type=int)
    parser.add_argument("--cohort")
    parser.add_argument("--status")
    parser.add_argument("--norm", default="z")
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--dry", action="store_true")
    a = parser.parse_args()
    d = a.data
    o = a.out
    k = a.action
    if k == "metadata":
        from prna_shared.metadata import metadata

        check(
            a.manifest and a.dest != Path("revision_runs/pn/bundles"),
            "Supply --manifest and a new --dest",
        )
        return metadata(d, a.manifest, a.dest)
    if k == "compare":
        from prna_shared.compare import compare

        check(a.items, "Pass --items followed by scored run folders")
        return compare(list(map(Path, a.items)), o)
    if k == "boxes":
        from prna_shared.boxes import cards

        return print(cards(o, a.norm, a.index or 0, a.cohort, a.status))
    if k == "split-figure":
        from prna_shared.boxes import split_panel

        return split_panel(table(d / "samples.csv"), o / "figures")
    if k == "fetch":
        return acquire(a.src, a.items, a.download, a.manifest)
    if k == "apollo":
        return apollo(a.src, a.dest, not a.download)
    if k == "rebuild":
        from prna_shared.rebuild import ccle

        return ccle(a.src, d)
    if k == "prepare":
        return prepare(d, a.kind, a.extra, a.raw, a.rebuilt)
    if k == "v2":
        from prna_shared.review import v2

        return v2(o)
    if k == "audit":
        return audit(d)
    if k == "partners":
        return edges(a.src, d)
    if k == "sct":
        s = d / "sct"
        shutil.copytree(
            a.upstream / "code/model",
            s / "code/model",
            ignore=shutil.ignore_patterns("__pycache__", ".git"),
        )
        shutil.copy(a.checkpoint, s / "10K.pt")
        save(
            s / "CHECKSUMS.json",
            {f.relative_to(s).as_posix(): sha(f) for f in s.rglob("*") if f.is_file()},
        )
        return
    if k == "plan":
        return plan(d, o, read(a.config))
    if k == "run":
        ids = (
            read(a.wave)[a.index]
            if a.wave
            else ([a.index] if a.index is not None else None)
        )
        return work(d, o, ids)
    if k == "score":
        return score(d, o)
    if k == "check":
        p, data, key = loadrun(d, o)
        idx = [i for i in range(len(p["tasks"])) if not valid_part(o, i, key)]
        print(len(idx), "missing or invalid of", len(p["tasks"]), idx[:25])
        return
    if k == "contrast":
        return contrasts(d, o, a.draws)
    if k == "export":
        return export(o)
    if k == "pack":
        return pack(d, o, a.dest, a.device)
    if k == "submit":
        return submit(o, a.device, a.mode, a.chunk, a.dry)
    if k == "collect":
        return collect(o, a.src)
    if k == "notebooks":
        from prna_shared.books import execute

        return execute(d, o, a.topics)
    if k == "figures":
        from prna_shared.books import topics
        from prna_shared.plots import show

        for topic in a.topics or [z[0] for ls in topics.values() for z in ls]:
            show(topic, d, o, False)


if __name__ == "__main__":
    main()
