# Technical viva — answers without notes

## 1. When is a box plot useful?

A box plot is useful when comparing the **distribution of one numeric variable
across a small number of groups** and the reader mainly needs the median, spread
and unusual values. It compresses many observations into five summaries (median,
Q1, Q3, whiskers, flagged points), so it is good for a compact group comparison
and for spotting skew or candidate outliers.

In this project the box plot compares `resolution_hours` by category. It also
overlays every ticket as a point because each group contains only one to four
tickets; with that little data a box can look authoritative while hiding the
individual values. A box plot is *not* a good choice for a single tiny sample, for
categorical counts, or when the shape of the distribution matters — a histogram
or strip plot communicates those better.

## 2. Why can correlation be misleading?

Correlation measures the strength of a **linear association** between two
variables, not a mechanism. It can mislead because:

- **Non-linearity:** a strong U-shaped relationship can have `r` near zero.
- **Outliers:** one extreme point can create or hide a correlation, especially
  with small samples. Here a single 30-hour ticket would move the estimate.
- **Confounding:** a third variable can create an association between two others
  (for example, complex tickets may be both slower and lower-rated).
- **Restricted range:** if one variable barely varies in the sample, `r` is
  unstable and can look small even when a real relationship exists.
- **Subgroups:** the overall correlation can reverse when groups are separated
  (Simpson's paradox).
- **Small samples:** with 4 pairs, `r = -0.09` has wide uncertainty and should not
  be treated as a reliable estimate.
- **Correlation is not causation:** even a strong association does not show that
  changing one variable would change the other, and it does not rule out reverse
  directionality.

The correct wording is "associated with" or "co-occurs in this sample", plus a
statement of sample size and caveats. That is what the generated findings do.

## 3. How can missingness itself contain information?

Missingness is often a **record of a process**, not random noise:

- An **open** ticket has no resolution time because it has not been resolved.
  Missingness in `resolution_hours` therefore encodes status.
- A customer may rate only after a very good or very bad experience, so a missing
  rating is *missing not at random* and the rated subset is not representative.
- A field may be absent for one team, channel or time period because of a form or
  integration change. The missingness pattern can reveal that change.
- Invalid values converted to missing can cluster in one category, signalling a
  data-entry or validation problem.
- The **pattern across columns** (for example, rating and resolution both missing)
  can distinguish an unfinished ticket from a recording failure.

This project shows the pattern in the missingness heatmap and reports counts and
percentages per column. It deliberately does **not** impute, because filling a
blank resolution time with a mean would erase the "still open" signal. Before
imputing, one should test whether missingness relates to the outcome and choose a
method that respects that mechanism.

## 4. How would you communicate an outlier to a non-technical stakeholder?

1. **Give context first:** "Most resolved tickets close in about 4 hours; the
   median is 4.25 hours."
2. **State the unusual case plainly:** "One ticket took 30 hours, about seven
   times the median."
3. **Show the effect, not just the number:** "Because of that one case, the mean
   is 8.9 hours, which makes the typical experience look slower than it is. The
   median is the safer summary."
4. **Check before judging:** "Is it a real long-running issue, a paused ticket, or
   a recording error? I would verify the ticket history before labelling it a
   data-quality problem."
5. **Say what is unknown:** "With only six resolved tickets, the 30-hour case
   also moves the outlier fence, so I would not generalise from it."
6. **Offer a next step:** review the ticket, decide whether to report it
   separately, and keep it in the data rather than deleting it silently.

In short: compare it with the typical range, quantify its effect on the summary,
verify whether it is real, and avoid blaming or hiding it.
