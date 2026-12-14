"""Task C findings: at least five, evidence-backed, caveated and non-causal."""

from __future__ import annotations

import pytest

from ticket_eda import compute_statistics, generate_findings, run_eda
from ticket_eda.findings import BANNED_CAUSAL_PHRASES, Finding, contains_causal_language


def _text(finding: Finding) -> str:
    return " ".join(
        [finding.title, finding.statement, finding.evidence, finding.caveat]
    )


def test_at_least_five_findings(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    assert len(findings) >= 5


def test_every_finding_has_evidence_and_a_chart(stats, profile, cleaned, plots) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    charts = {result.name for result in plots}
    for finding in findings:
        assert finding.title.strip()
        assert finding.statement.strip()
        assert finding.evidence.strip()
        assert finding.caveat.strip()
        assert finding.chart in charts


def test_every_finding_contains_a_number(stats, profile, cleaned) -> None:
    for finding in generate_findings(stats, profile, cleaned.quality):
        assert any(character.isdigit() for character in finding.evidence), finding.title


def test_findings_avoid_causal_language(stats, profile, cleaned) -> None:
    for finding in generate_findings(stats, profile, cleaned.quality):
        text = _text(finding)
        assert not contains_causal_language(text), f"{finding.title}: {text}"
        for phrase in BANNED_CAUSAL_PHRASES:
            assert phrase not in text.lower()


def test_findings_mention_association_not_causation(stats, profile, cleaned) -> None:
    text = " ".join(_text(finding) for finding in generate_findings(stats, profile, cleaned.quality))
    assert "association" in text.lower()
    assert "not evidence" in text.lower()


def test_category_finding_uses_the_largest_category(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    category = next(f for f in findings if f.chart == "category_counts")
    assert "Billing" in category.statement
    assert "4 of 8" in category.statement


def test_resolution_finding_mentions_median_and_maximum(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    resolution = next(f for f in findings if f.chart == "resolution_histogram" and "mean" in f.evidence)
    assert "4.25" in resolution.statement
    assert "30.00" in resolution.statement
    assert "median" in resolution.caveat.lower()


def test_missingness_finding_uses_the_most_missing_field(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    missing = next(f for f in findings if "missingness" in f.chart and "most incomplete" in f.statement)
    assert "customer_rating" in missing.statement
    assert "4 of 8" in missing.statement


def test_outlier_finding_reports_the_flagged_value(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    outlier = next(f for f in findings if "Outlier" in f.title)
    assert "1 resolution time" in outlier.statement
    assert "30.00" in outlier.statement


def test_quality_finding_counts_rejected_rows(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality)
    quality = next(f for f in findings if "Data quality" in f.title)
    assert "1 structurally malformed row" in quality.statement
    assert "rejected=1" in quality.evidence


def test_min_findings_is_respected(stats, profile, cleaned) -> None:
    findings = generate_findings(stats, profile, cleaned.quality, min_findings=12)
    assert len(findings) >= 12
    assert findings[-1].title == "Scope note"


def test_findings_are_deterministic(stats, profile, cleaned) -> None:
    first = [f.to_dict() for f in generate_findings(stats, profile, cleaned.quality)]
    second = [f.to_dict() for f in generate_findings(stats, profile, cleaned.quality)]
    assert first == second


def test_finding_markdown(stats, profile, cleaned) -> None:
    finding = generate_findings(stats, profile, cleaned.quality)[0]
    text = finding.to_markdown(1)
    assert text.startswith("### 1.")
    assert "**Observation.**" in text
    assert "**Evidence.**" in text
    assert "**Caveat.**" in text


def test_causal_helper_detects_bad_phrases() -> None:
    assert contains_causal_language("Because the app crashed, ratings fell.")
    assert contains_causal_language("Long resolution leads to lower ratings.")
    assert not contains_causal_language("Longer resolution is associated with lower ratings.")


def test_day02_findings_remain_complete(day02_path, project_root) -> None:
    report = run_eda(day02_path)
    assert len(report.findings) >= 5
    titles = " ".join(finding.title for finding in report.findings)
    assert "Customer ratings are unavailable" in titles
    assert "undetermined" in titles
    for finding in report.findings:
        assert not contains_causal_language(_text(finding))


def test_no_rating_dataset_reports_that_ratings_are_unavailable(cleaned) -> None:
    frame = cleaned.frame.drop(columns=["customer_rating"])
    stats_without = compute_statistics(frame)
    findings = generate_findings(stats_without)
    assert any(f.title == "Customer ratings are unavailable" for f in findings)
