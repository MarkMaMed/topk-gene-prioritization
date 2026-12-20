# Selecting Virtual Cell Models for Top-k Gene Prioritization

**Ziang Ma and Kunpeng Liu**  ·  [Cite this work](CITATION.cff)  ·  [Data sources](USAGE.md#data-access)

Which model should choose the ten genes to follow up? In five of six primary comparisons, the selection rules disagree. The observed gain for precision-based selection ranges from 0.144 to 1.012 additional hits per ten genes in those five comparisons.

| Start here | What you can do |
|---|---|
| [Review the paper](REVIEW.md) | Trace the main result from the archived inputs to the numerical checks. |
| [Look up a table or figure](PAPER_MAP.md) | 11 LaTeX tables · 2 figures · 19 toolkit tests |
| [Use the code](USAGE.md) | Score forecasts, handle ties and separate model selection from held-out evaluation. |

## Quick start

The offline workflow runs on a CPU without raw cell data, trained weights or a GPU. The tested environment used CPython 3.14.3 on Windows. Run these commands in a terminal with Python 3.14 available as `python`.

```bash
git clone https://github.com/MarkMaMed/topk-gene-prioritization.git
cd topk-gene-prioritization
python -m venv .venv
```

Activate with `source .venv/bin/activate` in Bash or zsh, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python reproduce.py --quick
```

Run 19 tests, a synthetic example and plot-data checks. Inspect `values.json`. The command prints the new directory under `outputs/quick_*`. See [installation and troubleshooting](USAGE.md#installation) for Conda and integrity checks.

## Choose your next step

| Goal | Command |
|---|---|
| Try the example in the [user guide](USAGE.md) | `python toolkit/examples/demo_budget_audit.py` |
| Verify the downloaded files | `python reproduce.py --check-only` |
| Reproduce the paper results from bundled inputs | `python reproduce.py` |

A successful full run prints its destination under `outputs/full_*`. Open `paper_check.json` there and match each result with the [table and figure index](PAPER_MAP.md). The analysis starts from archived result summaries. It verifies table text and plot inputs. New forecasts, model fitting and bootstrap estimation require external inputs.

## Explore the code

[Scoring API](toolkit/README.md) · [Model selection](toolkit/vc_budget_eval/selection.py) · [Study summaries](results/) · [Plot data](plot/prepare.py)

[Reproduction driver](reproduce.py) · [Pinned dependencies](requirements.txt) · [Conda environment](environment.yml) · [File checksums](SHA256SUMS)

## Citation and support

Cite the accompanying manuscript and record the commit from `git rev-parse HEAD`. For a reproducibility issue, include the commit, operating system, Python version, command and first failing check. Remove local paths and private inputs before posting.
