# Daily report — Day 07

**Topics learned:** Matplotlib figure/axes structure, titles/labels/scales,
Seaborn count/box/scatter/heatmap charts, univariate and bivariate EDA,
missingness and outlier analysis, and evidence-backed written findings.

**What I can explain without notes:**
Why a box plot suits group comparisons but needs points when groups are tiny;
why correlation is not causation and can be distorted by outliers, confounding,
subgroups and restricted range; how missingness can encode workflow (open tickets
have no resolution time); how to explain an outlier to a non-technical reader.

**Implementation completed:**
A `ticket_eda` package with a CSV loader that reports malformed rows, a cleaner
that never imputes, a Task A profiler, descriptive statistics and outlier checks,
eight labelled charts, ten generated findings with caveats, and a deterministic
Markdown/JSON report. A CLI and `main.py` wrapper reproduce everything.

**Tests/experiment results:**
`python -m pytest -q` -> **141 passed**. The report was generated for the Day 01
sample (8 analysed tickets, 1 malformed row excluded) and the Day 02 sample (11
tickets). Outputs are in `outputs/` and `docs/`.

**One bug or challenge and its root cause:**
Blank CSV fields were initially counted as "not a number" quality issues because
the raw strings (`""`, `" "`) reached `pd.to_numeric` before being normalised.
The root cause was applying numeric conversion to raw text instead of first
turning blank strings into `pd.NA`. The fix cleans the text first, so blanks are
missing values while genuinely invalid text is still reported.

**One design decision and why:**
I wrote a small strict CSV loader instead of using `pandas.read_csv` directly.
`read_csv` either raises or shifts/pads records with the wrong field count, which
was the exact Day 02 review defect. The loader rejects only the bad record with
its physical line number and continues processing later rows.

**Blocker and what I tried:**
The Windows Python environment blocks NumPy's compiled DLL through an Application
Control policy, so pandas/matplotlib could not be imported there. I verified the
implementation and the full suite with the WSL Python 3.12 environment and kept
the code platform-neutral (matplotlib `Agg` backend, no OS-specific paths).

**Tomorrow's plan:**
Add confidence intervals or a small bootstrap to quantify uncertainty, compare
the two ticket contracts side by side, and extend the report with a time-based
view once a timestamped series with more history is available.
