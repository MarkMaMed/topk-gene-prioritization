# User guide · Top-k gene prioritization

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

## Installation

Start with a clean clone or a downloaded ZIP extracted to a writable directory. Run commands from the directory containing [reproduce.py](reproduce.py). The [quick start](README.md#quick-start) uses a virtual environment. If you prefer Conda, use the following commands instead of the virtual environment and pip steps.

```bash
conda env create -f environment.yml
conda activate topk-gene-prioritization
```

Internet access or a local package cache is needed for installation. The standard replay and the example below run offline. The test environment used CPython 3.14.3 on Windows and the packages listed in [requirements.txt](requirements.txt).

## Run the scoring example

```bash
python toolkit/examples/demo_budget_audit.py
```

The [synthetic example](toolkit/examples/demo_budget_audit.py) constructs three forecast banks, scores them on a shared mask and compares selection rules on disjoint groups. The first section illustrates why two objectives can lead to different choices.

| Synthetic model | Brier score ↓ | Precision at 10 ↑ | Expected hits per 10 |
|---|---:|---:|---:|
| Calibrated_A | 0.06814 | 0.5830 | 5.83 |
| TopRank_B | 0.18596 | 0.8633 | 8.63 |
| Constant_C | 0.08785 | 0.0973 | 0.97 |

These values belong to the synthetic example. See [the review guide](REVIEW.md) for the study comparisons.

## Use your own predictions

Install the local toolkit in the active environment to import it from another project.

```bash
python -m pip install -e ./toolkit
python -m pytest -q toolkit/tests
```

1. Align probability arrays, binary differential-expression labels and a shared validity mask on the same rows and genes. Each array has shape `(rows, genes)`.
2. Fix the budget before evaluation. Use [`row_rank_profile` and `evaluate_panel`](toolkit/vc_budget_eval/core.py) for expected hits under uniform tie breaking, precision and calibration metrics.
3. Split by perturbation identity. Use [`isolated_selection_audit`](toolkit/vc_budget_eval/selection.py) to select a model on one group set and score it on a disjoint group set. Shared groups invalidate the held-out comparison.
4. Record the budget, mask and group definition with the result. Correlated cross-validation folds cannot supply independent replications.

The [toolkit guide](toolkit/README.md) describes the NumPy API. The full environment adds the dependencies for archive tests, statistical checks and figure generation.

## Run and verify

| Command | Purpose |
|---|---|
| `python reproduce.py --check-only` | Check the SHA-256 digest of each listed file with Python's standard library. |
| `python reproduce.py --quick` | Run 19 tests, a synthetic example and plot-data checks. Inspect `values.json`. |
| `python reproduce.py` | Run the complete offline analysis and write `paper_check.json` and figures. |
| `python reproduce.py --output ../analysis-runs` | Use a different output parent for the full run. |

The driver copies listed inputs to temporary storage. Successful runs create separate folders under the output parent. Follow the path printed on the final line. Keep original inputs unchanged so that checksums remain verifiable.

## Data access

- `results/` contains the archived numerical summaries and the budget sweep.
- `plot/prepare.py` checks the principal comparisons. `plot/render.py` builds both final figures and Table 3. The default uses bundled Matplotlib fonts. Set `USE_TEX=1` only with a working TeX installation for the optional TeX labels.
- `code/tables.py` builds the other ten tables. `code/labels.json` records the journal headings, row labels and presentation changes.
- `r6plan/` records the frozen protocols, hashes, input descriptions and deviations. These records document the original run. They cannot authenticate unavailable source files on a different machine.
- `code/` also holds the external analysis drivers. `external_helpers/` supplies their model definitions and calibration dependencies. Read [External data and execution](docs/EXTERNAL_DATA.md) before attempting the raw-input branch.

The principal data sources are [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) and [scPerturb](https://zenodo.org/records/10044268). The Sci-Plex3 compound manifest lists chemical identifiers and cell-line counts.

Access to third-party datasets and pretrained models depends on the terms of their original providers. Keep external archives, credentials and private outputs outside the checkout.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Installation cannot resolve a pinned package | Check `python --version`, the active environment and wheel availability for your platform. Try `python -m pip check` after installation. |
| An input is missing or its checksum differs | Run `python reproduce.py --check-only` in a clean copy. Check for local edits, line-ending changes and incomplete downloads. |
| Assertions are disabled | Start a normal Python process without `-O` or `PYTHONOPTIMIZE`. |
| The quick run has no `paper_check.json` | Run `python reproduce.py` for the full paper comparison. |
| A numerical check fails | Use the first failing script and the [index](PAPER_MAP.md) to isolate the table. Compare the same input bank, budget and units. |
| A PDF looks slightly different | Inspect the plotted values, labels and geometry. Fonts and PDF metadata can differ across systems. |

For a pristine archive or a clean Git checkout, `python reproduce.py --release-check` also checks the file inventory. On a ZIP extraction, run this before creating an environment or other files inside the extracted folder.
