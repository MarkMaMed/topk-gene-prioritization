# Selecting Virtual Cell Models for Top-k Gene Prioritization

**Ziang Ma and Kunpeng Liu**

If an experiment can follow up ten genes, which model should supply the list? This repository compares model selection by Brier score and precision at a fixed budget. It provides a NumPy scoring toolkit, integration tests, archived statistics and code to regenerate the figures and tables.

The full offline run regenerates all 11 table fragments and both figures from the supplied result summaries. The original training data, trained weights and full prediction archives must be obtained separately for a new raw-data analysis.

## Match results to the paper

Use the [table and figure map](PAPER_MAP.md) to find each experiment. The full command writes `paper_check.json` in its result directory. See [historical records](HISTORICAL_RECORDS.md) for the difference between historical digests and the public files. The table checks cover presentation and statistics from archived summaries. Applying the scoring toolkit to a new forecast bank is a separate task.

## Run from a fresh checkout

Use the repository root as the working directory. The offline analysis was tested on a CPU with CPython 3.14.3 on Windows. The requirements file pins the direct dependencies used for that test. Package installation needs an internet connection or a local wheel cache. All analysis commands below run without a network connection.

```bash
python -m venv .venv
# Activate in Bash or zsh
source .venv/bin/activate
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
python reproduce.py --quick
python reproduce.py
```

Conda users can replace the environment creation and pip steps with the following commands.

```bash
conda env create -f environment.yml
conda activate topk-gene-prioritization
```

The quick run executes the 19 toolkit tests, runs the synthetic demo, validates the external contrasts and writes the plotting data to values.json. The full run includes the main analyses and figure generation. Each successful run writes a new directory under `outputs/`. Use `--output` to select a different parent. The runner copies the tracked inputs to a temporary directory before executing the analysis. Tracked inputs are left unchanged.

```bash
python reproduce.py --check-only
python reproduce.py --output outputs
```

If installation fails, check that the environment uses CPython 3.14 and that pip has binary wheels available for your platform. The integrity check uses only Python's standard library. Run with assertions enabled. If it fails after a download, check for missing files or line-ending conversions before investigating numerical differences.

## Check the outputs

| Stage | Evidence produced |
|---|---|
| Scoring and selection | 19 tests covering ties, masks, degenerate rows, decomposition identities, grouped splits, synthetic archive scoring and retirement of the old scorer |
| Example | Console report for three synthetic models, a ranking reversal and disjoint selection and evaluation groups |
| Data extraction | `values.json` with 10 external study/pool rows, five primary disagreements and a 12-budget sweep |
| Rendering | Two PDF and PNG figures in `figures/` and 11 LaTeX fragments in `tables/` |

For the six primary comparisons, five adjusted intervals exclude zero and the two rules agree in the sixth. The extra hits range from 0.144 to 1.012 per ten selected genes in the five disagreements. The runner checks the generated table text and plot values against the journal-version references in `expected.json` after normalizing line endings. It does not compare PDF bytes.

## Reuse the scoring toolkit

```bash
python -m pip install -e ./toolkit
python -m pytest -q toolkit/tests
python toolkit/examples/demo_budget_audit.py
```

The [toolkit guide](toolkit/README.md) describes array shapes and model-selection functions. The scoring toolkit itself uses NumPy. The integration tests also import SciPy and h5py from the full environment. Supply a common gene mask, split by perturbation identity and keep the evaluation outcomes separate from model choice.

## How the analysis is organized

- `results/` contains the archived numerical summaries and the budget sweep.
- `plot/prepare.py` checks the principal comparisons. `plot/render.py` builds both final figures and Table 3. The default uses bundled Matplotlib fonts. Set `USE_TEX=1` only with a working TeX installation for the optional TeX labels.
- `code/tables.py` builds the other ten tables. `code/labels.json` records the journal headings, row labels and presentation changes.
- `r6plan/` records the frozen protocols, hashes, input descriptions and deviations. These records document the original run. They cannot authenticate unavailable source files on a different machine.
- `code/` also holds the external analysis drivers. `external_helpers/` supplies their model definitions and calibration dependencies. Read [External data and execution](docs/EXTERNAL_DATA.md) before attempting the raw-input branch.

## Check before sharing

Use `python reproduce.py --release-check` on a freshly extracted release before creating an environment, or after staging the initial Git commit. It compares the exact inventory and, in Git, the staged bytes against this release. It reports missing and extra files. Run `--check-only` for a normal integrity check after installation. A file inventory cannot check permissions granted by a provider.

The documentation credits the two manuscript authors. Raw measurements, individual prediction archives, fitted weights, private working directories and new run outputs are outside this release. Keep new data and external replays outside the repository. The public inputs are study-derived scores, aggregate statistics or protocol metadata. See the original providers for access terms.

The principal data sources are [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) and [scPerturb](https://zenodo.org/records/10044268). The Sci-Plex3 compound manifest lists chemical identifiers and cell-line counts.

## Citation and data use

See [CITATION.cff](CITATION.cff) for the authors and title. Record the commit used for each analysis. Use of third-party datasets and pretrained models remains subject to the terms of the original providers. Keep private inputs and credentials outside the repository.
