from .io import *

topics = {
    "07. benchmarks": [
        (
            "inventory",
            "Cohort inventory",
            "Verify paired rows and RNA range before comparing cohorts.",
        ),
        (
            "genes",
            "RNA intersections",
            "Count observed gene identifiers shared by each pair of sources.",
        ),
        (
            "ccle",
            "Held-out CCLE",
            "Compare protein-wise correlation on the fixed development and test split.",
        ),
        (
            "published",
            "Published protocols",
            "Original and augmented fits require a verified protocol and common test IDs.",
        ),
        (
            "partners",
            "Biological partners",
            "Compare CORUM and STRING with random partners and a full ElasticNet reference.",
        ),
        (
            "xu",
            "Xu cross-validation",
            "Keep the same fold assignments and compare within-study fits with augmented training.",
        ),
        (
            "dream",
            "DREAM challenge",
            "Use the official breast and ovarian tests. Keep results by tissue.",
        ),
        (
            "sct",
            "scTranslator",
            "Separate the released checkpoint from the fine-tuned model. Pretraining exposure matters.",
        ),
        (
            "neural",
            "Neural baselines",
            "Compare the MLP and the two adapted architectures on the same eligible targets.",
        ),
        (
            "glioma",
            "Glioma transfer",
            "Only compare the KNCC or other glioma studies actually present in this run.",
        ),
        (
            "cascade",
            "Prospective sufficiency",
            "Assignment precedes test scoring. Grey shows all assignments and teal shows confirmed successes.",
        ),
        (
            "coverage",
            "Defined correlations",
            "Report the share of measurable targets with defined PCC, alongside performance.",
        ),
    ],
    "08. expansion": [
        (
            "samples",
            "Sample ID overlap",
            "Cross-study sample names can collide. Review collisions before inferring identity.",
        ),
        (
            "proteins",
            "Protein intersections",
            "Blank entries are unavailable. Zero indicates no matching identifiers.",
        ),
        (
            "patients",
            "Donor identity",
            "Incomplete maps are masked. Review repeats, aliquots and tissue pairs.",
        ),
        (
            "normalization",
            "Before and after normalization",
            "The first split shows source and target distributions with identical bins inside each panel.",
        ),
        (
            "batch",
            "Cohort structure",
            "Fit separate PCA models on source RNA only and project held-out data into their coordinates.",
        ),
        (
            "ranking",
            "Rank discretization",
            "Compare within-sample percentiles to 10, 20 and 50 bins with tied values preserved.",
        ),
        (
            "loco",
            "Leave one cohort out",
            "Each column defines a source strategy. Score the same excluded cohort across columns.",
        ),
        (
            "platform",
            "Cross-platform transfer",
            "Report iTRAQ and label-free studies separately. No clinical test refitting.",
        ),
        (
            "curves",
            "Learning curves",
            "Within a source arm compare sample counts using repeated donor subsamples.",
        ),
        (
            "negative",
            "Negative transfer",
            "Negative differences indicate loss of sufficiency after adding CCLE.",
        ),
        (
            "integration",
            "Integration strategies",
            "Compare study-balanced pooling, sample pooling and independent-study ensembles.",
        ),
        (
            "interactions",
            "Normalization interactions",
            "Compare gain from adding CCLE relative to Z-score, in percentage points.",
        ),
        (
            "external",
            "APOLLO confirmation",
            "Only unlock after protocol freeze and overlap audit.",
        ),
        (
            "health",
            "Healthy tissues and cell lines",
            "Separate GTEx tissue-level analyses from transfer to new cell lines.",
        ),
        (
            "tissue",
            "Leave one tissue out",
            "Exclude studies and cell lines mapped to the test tissue before fitting.",
        ),
        (
            "overview",
            "Paper overview",
            "Primary endpoint is the fraction of eligible proteins reaching the locked threshold.",
        ),
        (
            "constant",
            "Constant predictions",
            "A zero denominator leaves correlation undefined. The protein remains in the eligible denominator.",
        ),
        ("timing", "Runtime audit", "Use measured pilot times to size Slurm waves."),
        (
            "transfer",
            "CCLE to clinical cohorts",
            "Evaluate models refitted on CCLE as frozen predictors.",
        ),
        (
            "all",
            "All-platform transfer",
            "Exclude one study and all overlapping donor IDs across platforms.",
        ),
        (
            "breadth",
            "Coverage across training cohorts",
            "This descriptive overlap does not determine the input panel of an outer fold.",
        ),
    ],
}


def build():
    import nbformat as nb

    for stage, ls in topics.items():
        for i, (k, title, body) in enumerate(ls, 1):
            code = """from pathlib import Path
import os, sys
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'pn.py').exists())
sys.path.insert(0,str(root))
from prna_shared.plots import show
from prna_shared.io import read
data = root / os.environ.get('PN_DATA','revision_runs/pn/input')
out = root / os.environ.get('PN_OUT','revision_runs/pn/pilot')
print('Source',read(data/'source.json')['kind'])
if (out/'plan.json').exists():
    config=read(out/'plan.json')['config']
    print('Experiments',config['experiments'],'| Target limit',config['limit'] or 'all')"""
            cells = [
                nb.v4.new_markdown_cell("# " + title + "\n\n" + body),
                nb.v4.new_code_cell(code),
                nb.v4.new_code_cell("show(" + repr(k) + ",data,out)"),
                nb.v4.new_markdown_cell(
                    "Source tables and vector graphics are exported to the run’s figures directory. No estimate is drawn for an experiment that has not been evaluated."
                ),
            ]
            if k == "cascade":
                cells.insert(
                    -1,
                    nb.v4.new_code_cell(
                        """from prna_shared.boxes import cards
from IPython.display import display, Image
import pandas as pd
if (out/'cascade.csv').exists():
    summary = pd.read_csv(out/'cascade.csv')
    if len(summary):
        chosen = summary.loc[summary.norm.eq('z')] if summary.norm.eq('z').any() else summary
        first = chosen.iloc[0]
        basename = cards(out, first.norm, int(first.id), first.cohort, first.status)
        display(Image(filename=str(out/'figures'/(basename+'.png'))))
        display(chosen[['id','norm','cohort','status','assigned','total','passed']].head(24))"""
                    ),
                )
            book = nb.v4.new_notebook(
                cells=cells,
                metadata=dict(
                    kernelspec=dict(
                        name="python3", language="python", display_name="Python 3"
                    )
                ),
            )
            nb.write(book, ROOT / stage / "notebooks" / f"{i:02}_{k}.ipynb")


def execute(d, out, topics_filter=None):
    import nbformat as nb
    from nbclient import NotebookClient

    os.environ.update(
        PN_DATA=str(d.resolve()), PN_OUT=str(out.resolve()), MPLBACKEND="Agg"
    )
    ex = out / "executed"
    ex.mkdir(exist_ok=True, parents=True)
    for stage in topics:
        for f in sorted((ROOT / stage / "notebooks").glob("*.ipynb")):
            if topics_filter and f.stem[3:] not in topics_filter:
                continue
            book = nb.read(f, as_version=4)
            import base64, contextlib, io
            from unittest.mock import patch

            # Only execute packaged notebook cells. This also runs without an open Jupyter TCP port.
            ns = {}
            counter = 0
            for cell in book.cells:
                if cell.cell_type != "code":
                    continue
                counter += 1
                cell.execution_count = counter
                cell.outputs = []
                stream = io.StringIO()

                def capture(obj):
                    if isinstance(obj, pd.DataFrame):
                        payload = {
                            "text/html": obj.to_html(),
                            "text/plain": obj.to_string(),
                        }
                    else:
                        payload = {
                            "image/png": base64.b64encode(obj.data).decode("ascii")
                        }
                    cell.outputs.append(nb.v4.new_output("display_data", data=payload))

                with contextlib.redirect_stdout(stream), patch(
                    "IPython.display.display", capture
                ):
                    exec(compile(cell.source, str(f), "exec"), ns)
                if stream.getvalue():
                    cell.outputs.insert(
                        0,
                        nb.v4.new_output(
                            "stream", name="stdout", text=stream.getvalue()
                        ),
                    )
            nb.validate(book)
            nb.write(book, ex / (stage[:2] + "_" + f.name))
            print(f.name, flush=True)
