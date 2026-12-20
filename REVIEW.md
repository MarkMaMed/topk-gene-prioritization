# Reviewer guide · Top-k gene prioritization

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

The analysis starts from archived result summaries. It verifies table text and plot inputs. New forecasts, model fitting and bootstrap estimation require external inputs. The offline workflow evaluates the archived study inputs. Training from raw cells is outside its scope.

## Reproduce the paper

Follow the [installation instructions](README.md#quick-start). From the repository root, run these commands in the active environment. The full command also works on its own.

```bash
python reproduce.py --check-only
python reproduce.py --quick
python reproduce.py
```

- **Quick check.** Run 19 tests, a synthetic example and plot-data checks. Inspect `values.json`.
- **Full check.** Open `paper_check.json` in the directory printed after `PASS. Results`. The `tables` list should contain 11 filenames. The `verification` message confirms that both the fragment text and plot inputs matched. Inspect `values.json` for the underlying plot values.
- **Trace a result.** The [table index](PAPER_MAP.md#tables) links to the evidence for each table. The [figure index](PAPER_MAP.md#figures) lists the PDF names and rendering scripts. Paths to generated files below are relative to the new run directory.

## Follow the model-selection result

1. Start with the [archived study summaries](results/), including [the reconciled panels](results/r6_perturbench_reconciled.json) and [the budget sweep](results/tahoe_budget_sweep_r6.csv).
2. Inspect [the extraction and consistency checks](plot/prepare.py). The quick run writes `values.json`. Check the 10 entries in `external` and the 12 budgets in `sweep`. The [synthetic demonstration](toolkit/examples/demo_budget_audit.py) tests the implementation separately.
3. In a full run, follow the external comparisons into `tables/tab3_external.tex` and `figures/fig2_external.pdf`. [The renderer](plot/render.py) builds Table 3 and both figures. [The table script](code/tables.py) creates the other ten tables using [the paper labels](code/labels.json).

The two selection rules disagree in five of the six primary comparisons. In each disagreement the adjusted interval excludes zero. In the remaining comparison both rules select the same model. The five observed gains range from 0.144 to 1.012 extra hits per ten genes.

The [expected digests](expected.json) cover the 11 table fragments and the plot values after newline normalization. [Historical records](HISTORICAL_RECORDS.md) explain differences between the original and portable files. The [external workflow](docs/EXTERNAL_DATA.md) describes which original inputs are required for a new analysis.

## Check the outputs

| Stage | Evidence produced |
|---|---|
| Scoring and selection | 19 tests covering ties, masks, degenerate rows, decomposition identities, grouped splits, synthetic archive scoring and retirement of the old scorer |
| Example | Console report for three synthetic models, a ranking reversal and disjoint selection and evaluation groups |
| Data extraction | `values.json` with 10 external study/pool rows, five primary disagreements and a 12-budget sweep |
| Rendering | Two PDF and PNG figures in `figures/` and 11 LaTeX fragments in `tables/` |

The runner checks the generated table text and plot values against the journal-version references in `expected.json` after normalizing line endings. It does not compare PDF bytes.

## Reporting a discrepancy

Include the first failed check and the commit from `git rev-parse HEAD`. See [data access](USAGE.md#data-access) for original providers and [troubleshooting](USAGE.md#troubleshooting) for platform differences. Run the comparisons with the packaged checksums intact.
