# Table and figure index

[Overview](README.md) · [Reviewer guide](REVIEW.md) · [Table and figure index](PAPER_MAP.md) · [User guide](USAGE.md)

The 11 generated fragments contain the same 150 header and data lines with column separators as the journal source after ignoring whitespace. The full command verifies all 11 file digests and the plot input digest after newline normalization. The original forecasts, calibration fits and bootstrap runs are not regenerated from cells. Inspect results/ for the archived Tahoe summary and budget sweep, the two raw-study summaries, the reconciled panels, and additional sensitivity results. The 19 toolkit tests cover the scoring implementation using small fixtures.

Run the full workflow with `python reproduce.py`. Open `paper_check.json` in the new full run directory. A failed numerical comparison stops the run. The quick mode runs a subset only. The mappings follow the accompanying manuscript. The table labels identify the LaTeX source even if a future edition changes the numbering.

## Tables

| Table | Source label | Evidence | Comparison |
|---|---|---|---|
| 1 | `tahoe_models` | `tables/tab1_tahoe.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 2 | `tahoe_sel` | `tables/tab2_tahoe_selection.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 3 | `external` | `tables/tab3_external.tex` · [`plot/render.py`](plot/render.py) | Fragment checksum |
| 4 | `app_sweep` | `tables/tabA_tahoe_sweep.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 5 | `app_ext_full` | `tables/tabA_ext_full.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 6 | `app_ext_sec` | `tables/tabA_ext_secondary.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 7 | `app_prop22_se` | `tables/tabA_prop22_se.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 8 | `app_calib` | `tables/tabA_calib.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 9 | `app_sym_calib` | `tables/tabA_sym_calib.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 10 | `app_pb_sens` | `tables/tabA_pb_sensitivity.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |
| 11 | `app_controls` | `tables/tabA_controls.tex` · [`code/tables.py`](code/tables.py) | Fragment checksum |

## Figures

| Figure | File under figures/ | Generator |
|---|---|---|
| 1 | `fig1_hero.pdf` | [`plot/render.py`](plot/render.py) |
| 2 | `fig2_external.pdf` | [`plot/render.py`](plot/render.py) |

Plot rendering may vary with font selection and PDF processing. Compare data labels, values and geometry before comparing file bytes.
