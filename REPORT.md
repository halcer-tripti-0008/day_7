# Day 07 — Technical report

This file collects the written deliverables that are not code: the viva answers,
the daily report, and the actual results of the latest run.

## Results (actual)

- **Tests:** 141 passed — full verbose output in [`docs/test_output.txt`](docs/test_output.txt).
- **Day 01 run:** 8 analysed tickets, 1 malformed row excluded, 10 findings,
  8 figures — [`outputs/report.md`](outputs/report.md).
- **Day 02 run:** 11 analysed tickets, 0 malformed rows, 10 findings, 7 figures —
  [`outputs/day02/report.md`](outputs/day02/report.md).
- **CLI log:** [`docs/eda_output.txt`](docs/eda_output.txt).

## Technical viva

### 1. When is a box plot useful?

When comparing the distribution of one numeric variable across a small number of
groups and the reader mainly needs the median, spread and candidate outliers. It
is compact and robust to skew. In this project the box plot compares resolution
time by category, with every ticket overlaid because each group has only one to
four values; a box alone would hide that. It is not suitable for categorical
counts, a single tiny sample, or when the full shape matters (use a histogram).

### 2. Why can correlation be misleading?

Correlation measures linear association, not a mechanism. It can be weakened by
non-linearity, distorted by one outlier, produced by a confounder, changed by
restricting the range, reversed when subgroups are combined, and unstable in a
small sample. Here `r = -0.09` over four pairs is not a reliable estimate. Even a
strong association does not show that changing one variable would change the
other. Findings therefore say "associated" and state the pair count and caveats.

### 3. How can missingness itself contain information?

Missingness often records a process: an open ticket has no resolution time; a
customer may rate only after an extreme experience; a field may be absent for one
team or one integration. The pattern across columns can distinguish an unfinished
ticket from a recording failure. This project shows the pattern in a missingness
heatmap and profiles every column, but never imputes. Filling a blank resolution
time with a mean would erase the "still open" signal.

### 4. How would you communicate an outlier to a non-technical stakeholder?

Give the typical case first ("median 4.25 hours"), then the unusual one ("one
ticket took 30 hours, about seven times the median"), then its effect ("it pulls
the mean to 8.9 hours"), then verify ("is it a real long-running case or a
recording error?") and state the uncertainty ("with six resolved tickets, one case
moves the outlier fence"). Keep the value in the data and report it separately;
do not delete or silently smooth it.

## Daily report

**Topics learned:** Matplotlib figure/axes concepts and readable scales; Seaborn
count, box, scatter and heatmap charts; univariate/bivariate EDA; missingness and
outlier analysis; evidence-backed communication.

**What I can explain without notes:** box-plot selection, correlation pitfalls,
informative missingness, and how to explain an outlier without implying blame or
causation.

**Implementation completed:** a `ticket_eda` package with strict CSV loading,
non-imputing cleaning, Task A profiling, descriptive statistics and outlier
checks, eight labelled charts, ten generated findings with caveats, and a
deterministic Markdown/JSON report, plus CLI and tests.

**Tests/experiment results:** `141 passed`. Day 01: 8 analysed tickets, 9 missing
cells, resolution median 4.25 h, mean 8.92 h, one 30 h IQR outlier. Day 02: 11
tickets, 4 resolution values, no rating data.

**One bug or challenge and its root cause:** blank CSV cells were initially
counted as "not a number" quality issues because raw strings reached
`pd.to_numeric` before blank normalisation. The fix converts blank strings to
`pd.NA` first, so blanks are missing while genuinely invalid text is still
reported.

**One design decision and why:** a strict stdlib CSV reader instead of
`pandas.read_csv`, because a row with the wrong field count must be rejected with
its line number and must not shift later columns (the Day 02 review defect).

**Blocker and what I tried:** Windows Application Control blocks NumPy's DLL, so
the suite was verified with WSL Python 3.12; the code stays OS-neutral and forces
the matplotlib `Agg` backend.

**Tomorrow's plan:** add confidence intervals/bootstrap uncertainty, compare the
two contracts in one report, and add a time view when a longer timestamped series
is available.
