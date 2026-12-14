# Day 07 — Ticket Data Visualisation & Exploratory Data Analysis

A small, reproducible EDA project for the support-ticket dataset. It profiles the
raw file, applies documented cleaning rules, builds eight readable charts, writes
ten evidence-backed findings, and saves a Markdown/JSON report.

The project is deliberately split into one module per responsibility:

```
day-07/
  ticket_eda/
    loader.py      # CSV -> raw frame + rejected rows (shape only)
    cleaning.py    # documented value rules + quality report (no imputation)
    profile.py     # Task A: row/column profile, missingness, uniques, stats
    statistics.py  # descriptive statistics, correlations, IQR/z-score outliers
    plotting.py    # Task B: eight charts with titles, labels, scales, captions
    findings.py    # Task C: observations tied to evidence and caveats
    report.py      # Task D: deterministic Markdown + JSON report
    cli.py         # python -m ticket_eda ...
  data/
    day01_tickets.csv   # seven-column sample (default)
    tickets.csv         # Day 02 timestamped sample
    day02_tickets.csv   # identical copy with a descriptive name
  tests/                # 141 pytest cases
  docs/                 # test output, CLI output, viva answers, daily report
  outputs/              # generated report, JSON and PNG figures
  main.py               # python main.py ... convenience wrapper
```

## Setup

Python 3.10+ with `pandas`, `numpy`, `matplotlib` and `seaborn`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

On this machine the Windows Python is blocked by an Application Control policy
from loading the NumPy DLL, so the verified test run used the WSL Linux Python
3.12 environment described in `docs/test_output.txt`. The code itself is
platform-neutral and forces matplotlib's headless `Agg` backend.

## Usage

```bash
# Default Day 01 sample -> outputs/report.md + JSON + figures/
python -m ticket_eda

# Explicit file and output directory
python -m ticket_eda data/day01_tickets.csv --out outputs
python -m ticket_eda data/tickets.csv --out outputs/day02

# Markdown/JSON only, no PNG files
python -m ticket_eda data/day01_tickets.csv --out outputs --no-figures

# Equivalent wrapper without installing the package
python main.py data/day01_tickets.csv --out outputs
```

The CLI prints a short summary and exits with status 0 on success. Expected input
problems (missing file, duplicate header, missing required column, no usable
rows) print a one-line error and exit 1 without a traceback.

Python API:

```python
from ticket_eda import run_eda

report = run_eda("data/day01_tickets.csv", output_dir="outputs")
print(report.statistics.resolution_mean)
print(report.findings[0].statement)
print(report.to_markdown())
```

## Supported CSV contracts

Header names are trimmed, lower-cased, and internal whitespace becomes `_`
(`" Ticket_ID "` -> `ticket_id`). Empty and duplicate names are rejected rather
than silently merged.

| Schema | Detected when | Required columns |
|---|---|---|
| `day01` | `category` present, no `created_at` | `ticket_id`, `category`, `priority`, `status` |
| `day02` | `created_at` present | `ticket_id`, `priority`, `status`, `created_at` |
| `generic` | none of the above | `ticket_id`, `priority`, `status` |

Known optional columns include `description`, `resolution_time_hours`,
`customer_rating`, `customer`, `subject`, `resolved_at`. Extra distinctly named
columns are kept in the frame and profiled.

Structural rules (loader):

- UTF-8 / UTF-8-BOM, comma-separated, one header row.
- Blank lines are skipped.
- A data row whose field count differs from the header is rejected with its
  physical line number; later rows are still processed. Fields are never mapped
  by position past the header.
- Broken quoting and empty/duplicate header names stop the run with a clear
  error.

Value rules (cleaner), all documented and **never imputed**:

| Rule | Result |
|---|---|
| Trim text, collapse repeated whitespace | normalized text |
| `category` title case | `account` -> `Account` |
| `priority` / `status` lower case, spaces/hyphens to `_` | canonical labels |
| Unknown priority/status | missing (`pd.NA`) + quality issue |
| `resolution_time_hours` non-numeric, negative, infinite | missing + quality issue |
| `customer_rating` not an integer 1–5 | missing + quality issue |
| `created_at` / `resolved_at` not ISO-8601 | `NaT` + quality issue |
| `resolved_at` earlier than `created_at` | missing derived duration + issue |
| `resolution_hours` | recorded hours if present, else the timestamp difference |

The raw frame is copied, never mutated. Missing values stay missing; the report
counts them. Exact duplicate rows and duplicate ticket ids are counted, not
silently dropped. Structurally malformed rows are excluded before cleaning and
their count is carried into the report.

## Task coverage

### Task A — Data profile
`profile_data(frame)` reports:

- rows, columns, dtypes, memory usage;
- non-null count, missing count, missing percentage, unique count, top value;
- numeric mean, median, std, min, Q1, Q3, max;
- duplicate rows, duplicate ticket ids, constant and high-cardinality columns;
- tidy `missingness()`, `numeric_summary()` and `categorical_summary()` tables.

Sample Day 01 result: 8 analysed rows, 9 missing cells, `customer_rating`
missing in 50% of rows, resolution time median 4.25 h.

### Task B — Visual analysis
`TicketPlotter(frame).plot_all()` returns at least four (eight for the sample):

1. `category_counts` — bar chart of category volume.
2. `priority_counts` — horizontal bar chart in low/medium/high/urgent order.
3. `status_counts` — bar chart of resolved/closed/open/in-progress.
4. `resolution_histogram` — numeric distribution with the median line.
5. `resolution_by_category_box` — box plot with every ticket overlaid.
6. `rating_vs_resolution_scatter` — relationship view with pair count and `r`.
7. `missingness_matrix` — row-by-column missingness heatmap.
8. `correlation_heatmap` — Pearson correlation for numeric fields.

Every chart has a title, both axis labels, a unit-bearing scale, integer ticks on
count axes, and a caption that states the sample size and a reading caveat.
Missing columns produce a labelled empty-state chart instead of an unlabelled
blank axis. Figures are saved at 150 dpi under `outputs/figures/`.

### Task C — Findings
`generate_findings(stats, profile, quality)` returns ten observations, each with:

- a plain statement;
- the exact counts/statistics that support it;
- the chart that shows it;
- a caveat about sample size, missingness or interpretation.

The findings are generated from the data, so they change when the data changes.
They use "association" language and avoid causal verbs. On the Day 01 sample:

1. Billing is the largest category (4 of 8, 50%).
2. Low/medium priority is 5 of 7 valid priorities (71%).
3. 6 of 8 tickets are resolved or closed (75%).
4. Resolution time is right-skewed: mean 8.92 h, median 4.25 h, max 30 h.
5. Category means differ (Technical 12 h vs Account 2 h) but groups have 1–4 tickets.
6. `customer_rating` is the most incomplete field (4 of 8, 50%).
7. Among 4 rated tickets the mean is 3.50 and 2 are rated 4–5.
8. Rating vs resolution has a weak negative Pearson `r = -0.09` over 4 pairs.
9. The IQR rule flags one 30 h resolution time as unusual.
10. One malformed row is excluded and two invalid values become missing.

### Task D — Reproducibility
`run_eda()` performs the whole pipeline and `report.save()` writes:

```
outputs/report.md        human-readable report with figures and limitations
outputs/report.json      complete machine-readable payload
outputs/profile.json     Task A profile
outputs/statistics.json  descriptive statistics and outliers
outputs/findings.json    Task C observations and caveats
outputs/figures/*.png    eight charts
```

The same input produces byte-identical JSON and Markdown (figures use stable
names; no timestamps or random values are embedded). `tests/test_report.py`
asserts this.

Reproduce exactly:

```bash
python -m ticket_eda data/day01_tickets.csv --out outputs
python -m pytest -q
```

## Design decisions worth explaining

- **Own CSV reader instead of `pandas.read_csv`.** `read_csv` either errors or
  silently shifts/pads a row with the wrong field count. The Day 02 review found
  exactly that defect class, so the loader validates field counts and reports the
  physical line number while continuing with later rows.
- **Cleaning never imputes.** A blank resolution time often means "still open".
  Replacing it with the mean would erase information and invent precision.
- **A derived column, not a destructive edit.** `resolution_hours` is added while
  `resolution_time_hours` and the timestamps stay available for auditing.
- **Charts are objects.** `PlotResult` carries the figure, caption and saved path,
  so tests inspect titles/labels without a display and the report embeds the same
  caption the author wrote.
- **Findings are generated, not hard-coded.** They read the statistics dataclass,
  so a different file yields different, still evidence-backed observations.
- **One responsibility per module.** Parsing, cleaning, profiling, charting,
  narrative and file output can each be tested and replaced independently.

## Assumptions and limitations

- The CSV is UTF-8, comma-separated, with one header row and one record per line
  (quoted newlines inside a field are supported).
- Timestamps must be ISO-8601 (`2025-01-05 09:00`, `2025-01-05T09:00:00`,
  optionally with an offset). `09/01/2025` is rejected instead of guessing day
  and month.
- Timestamps are normalised to UTC; a naive value is treated as UTC.
- The sample is tiny (8 analysed tickets in Day 01, 11 in Day 02). One ticket can
  change a percentage by 12+ points; charts and means are sensitive to a single
  case.
- The file is a snapshot. It cannot show a time trend, seasonality, SLA history
  or before/after effects.
- Missingness is retained and may be informative (open tickets legitimately lack
  a resolution time). Ratings may be missing not at random.
- Invalid values become missing and are counted. That is transparent but can
  bias group comparisons if invalidity is concentrated in one group.
- Pearson correlation is pairwise-complete and assumes a linear relationship.
  With 4 pairs it is unstable; zero/weak correlation does not mean independence.
- IQR/z-score outliers are descriptive flags, not proof of data-entry error.
- No confidence intervals, hypothesis tests or controlled comparisons are
  performed. **Correlation is not causation.**

## Acceptance criteria

- [x] Plots have titles, labels and appropriate scales.
- [x] Claims are supported by data (each finding names its evidence and chart).
- [x] Correlation is not described as causation (findings use association language;
      the limitations state the distinction explicitly).
- [x] Data limitations and outliers are discussed (limitations section, IQR check,
      small-group caveats).
- [x] Analysis can be rerun from documented steps (CLI + README + deterministic tests).

## Submission artifacts

- `docs/test_output.txt` — actual `pytest -q` run (141 passed).
- `docs/eda_output.txt` — actual CLI run on both datasets.
- `outputs/report.md`, `outputs/report.json`, `outputs/profile.json`,
  `outputs/statistics.json`, `outputs/findings.json`, `outputs/figures/*.png`.
- `docs/VIVA_ANSWERS.md` — the four technical-viva questions answered.
- `docs/DAILY_REPORT.md` — filled daily-report template.
- `REPORT.md` — combined results, viva answers and daily report.
