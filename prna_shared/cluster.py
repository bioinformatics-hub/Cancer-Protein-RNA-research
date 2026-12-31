"""Generate reproducible portable bundles. No submission during packaging."""

from .run import *
import subprocess, tarfile, math, sys


def pack(d, out, dest, device):
    plan, _, key = loadrun(d, out)
    check(any(z["device"] == device for z in plan["tasks"]), "No tasks for device")
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / (out.name + "_" + device + ".tar.gz")
    check(not target.exists(), "Bundle already exists")
    with tarfile.open(target.with_suffix(".partial"), "w:gz", compresslevel=2) as tar:
        for name in [
            "pn.py",
            "requirements-pn.txt",
            "requirements-neural.txt",
            "prna_shared",
            "hpc",
        ]:
            tar.add(
                ROOT / name,
                arcname="prna_exp/" + name,
                filter=lambda f: None if "__pycache__" in f.name else f,
            )
        for name in plan["hashes"]:
            if "/" not in name:
                tar.add(d / name, arcname="prna_exp/data/" + name)
        if (
            any(k.startswith("sct") for k in plan["config"]["models"])
            and device == "gpu"
        ):
            tar.add(d / "sct", arcname="prna_exp/data/sct")
        for name in ("plan.json", "tasks.csv", "splits.csv"):
            tar.add(out / name, arcname="prna_exp/output/" + name)
    target.with_suffix(".partial").replace(target)
    save(target.with_suffix(".json"), dict(sha256=sha(target), plan=key, device=device))
    print(target, round(target.stat().st_size / 2**20, 2), "MiB")


def bundle_ids(out, dev, how, block, occupied):
    plan = read(out / "plan.json")
    key = sha(out / "plan.json")
    idx = [
        i
        for i, t in enumerate(plan["tasks"])
        if t["device"] == dev and not valid_part(out, i, key)
    ]
    if not idx:
        return []
    if how == "pilot":
        idx = idx[:1]
    slots = min(29, 30 - occupied)
    check(slots > 0, "QoS submission limit reached. No submission made.")
    return [idx[i : i + block] for i in range(0, min(len(idx), slots * block), block)]


def submit(out, dev, how, block, dry=False):
    check(block >= 1, "Invalid chunk")
    if not dry:
        jobs = subprocess.check_output(
            ["squeue", "-h", "-r", "-u", os.environ["USER"], "-o", "%i|%j|%T"],
            text=True,
        ).splitlines()
    else:
        jobs = []
    name = "pn" + sha(out / "plan.json")[:7] + dev
    check(
        all("|" + name + "|" not in row for row in jobs),
        "This array is already active. Wait for completion before resuming.",
    )
    groups = bundle_ids(out, dev, how, block, len(jobs))
    if not groups:
        print("All tasks complete.")
        return
    batch = out / ("wave_" + dev + "_" + str(time.time_ns()) + ".json")
    save(batch, groups)
    (ROOT / "logs").mkdir(exist_ok=True)
    n = len(groups)
    opts = [
        "sbatch",
        "--job-name=" + name,
        "--array=0-" + str(n - 1) + "%" + str(min(10, n)),
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=" + os.getenv("CPUS", "4"),
        "--mem=" + os.getenv("MEM", "16G" if dev == "cpu" else "32G"),
        "--time=" + os.getenv("WALLTIME", "2-00:00:00" if dev == "cpu" else "23:00:00"),
        "--partition="
        + os.getenv("PARTITION", "compute" if dev == "cpu" else "gpunew"),
        "--output=logs/%A_%a.out",
        "--error=logs/%A_%a.err",
    ]
    if dev == "gpu":
        opts.append("--gres=" + os.getenv("GRES", "gpu:1"))
    opts += ["hpc/task.sh", str(batch), sys.executable]
    print(
        "Active tasks:",
        len(jobs),
        "submitting:",
        n,
        "planned work units:",
        sum(map(len, groups)),
    )
    print(" ".join(opts))
    if not dry:
        subprocess.run(opts, cwd=ROOT, check=True)


def collect(out, folder):
    ntasks = len(read(out / "plan.json")["tasks"])
    key = sha(out / "plan.json")
    (out / "parts").mkdir(exist_ok=True)
    count = 0
    for rec in (folder / "parts").glob("*.json"):
        i = int(rec.stem)
        check(0 <= i < ntasks, "Unexpected part")
        check(valid_part(folder, i, key), "Invalid/mixed/corrupt part " + str(i))
        for f in [result(folder, i), rec]:
            dest = out / "parts" / f.name
            if dest.exists():
                check(sha(dest) == sha(f), "Refusing to overwrite " + str(dest))
            else:
                shutil.copyfile(f, dest)
        count += 1
    check(count, "No completed results to collect")
    print("Collected", count)
