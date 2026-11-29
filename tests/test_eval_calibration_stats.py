"""Agreement maths and the calibration report: Wilson, kappa, majority verdicts, flips."""

import json
from pathlib import Path

import pytest

from evals.calibration.grading import Grade
from evals.calibration.labels import Label, LabelledTurn
from evals.calibration.report import (
    agreement,
    format_counts,
    format_report,
    load_report,
    summarize,
)
from evals.calibration.stats import cohen_kappa, kappa_interval, wilson
from evals.errors import EvalSetupError
from evals.evaluators import Turn


def _grade(
    label: bool,
    verdicts: tuple[bool, ...],
    source: str = "built",
    metric: str = "tool_selection",
    errors: int = 0,
    item_id: str = "P3-01+x",
    silver: bool | None = None,
) -> Grade:
    """Build a grade.

    Args:
        label: Expected verdict.
        verdicts: The judge's verdicts.
        source: Label source.
        metric: Judge metric.
        errors: Failed judge calls.
        item_id: The item.
        silver: The silver label a human label replaced, if any.

    Returns:
        The grade, with one reasoning per verdict.
    """
    return Grade(
        item_id=item_id,
        case_id=item_id[:5],
        run_id=f"run-{item_id}",
        source=source,  # type: ignore[arg-type]
        metric=metric,
        label=label,
        verdicts=verdicts,
        reasonings=tuple(f"reason {i}" for i in range(len(verdicts))),
        errors=errors,
        silver=silver,
    )


def test_wilson_interval_matches_the_formula() -> None:
    """8 of 10 gives the textbook Wilson interval, and 0 of 5 starts at zero."""
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(0, 5)[0] == 0.0


def test_wilson_needs_trials() -> None:
    """No trials, or more successes than trials, is an error."""
    with pytest.raises(ValueError, match="n > 0"):
        wilson(0, 0)
    with pytest.raises(ValueError, match="successes"):
        wilson(3, 2)


def test_kappa_on_a_hand_computed_table() -> None:
    """TP 20, FN 5, FP 10, TN 15: observed 0.7, chance 0.5, so kappa 0.4."""
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_kappa_is_undefined_without_variation() -> None:
    """All labels and verdicts the same value: chance agreement is 1, kappa undefined."""
    assert cohen_kappa([(True, True)] * 5) is None
    assert cohen_kappa([]) is None
    assert kappa_interval([(True, True)] * 5) is None


def test_kappa_is_undefined_when_every_label_is_the_same() -> None:
    """With only pass labels kappa is 0 whatever the judge does, so it isn't reported."""
    pairs = [(True, True)] * 39 + [(True, False)] * 11
    assert cohen_kappa(pairs) is None
    assert kappa_interval(pairs) is None


def test_kappa_of_a_judge_that_always_passes_is_zero() -> None:
    """Labels vary but every verdict passes: no better than chance, so kappa 0."""
    pairs = [(True, True)] * 8 + [(False, True)] * 2
    assert cohen_kappa(pairs) == 0.0


def test_kappa_interval_is_reproducible_and_contains_kappa() -> None:
    """The same seed gives the same interval, and it brackets the point estimate."""
    pairs = [(True, True)] * 8 + [(True, False)] * 2 + [(False, False)] * 6 + [(False, True)] * 1
    interval = kappa_interval(pairs)
    kappa = cohen_kappa(pairs)
    assert interval is not None and kappa is not None
    assert interval == kappa_interval(pairs)
    assert interval[0] <= kappa <= interval[1]


def test_perfect_agreement_has_kappa_but_no_interval() -> None:
    """Without a disagreement every resample agrees too, so no collapsed interval is given."""
    pairs = [(True, True)] * 34 + [(False, False)] * 12
    assert cohen_kappa(pairs) == 1.0
    assert kappa_interval(pairs) is None


def test_single_verdicts_have_no_flip_rate() -> None:
    """With one verdict per item nothing can flip, so the flip rate is not reported as 0%."""
    grades = [_grade(True, (True,)), _grade(False, (False,))]
    row = agreement(grades, "tool_selection", "all")
    assert (row.flip_rate, row.kappa, row.kappa_ci) == (None, 1.0, None)
    report = summarize(
        grades,
        experiment="exp",
        judge={"provider": "openai"},
        prompt_versions={"tool_selection": "v1"},
        repeats=1,
    )
    (all_row,) = [line for line in format_report(report).splitlines() if " all " in line]
    assert all_row.split()[-3:] == ["1.00", "n/a", "0"]


def test_grade_uses_the_majority_verdict_and_notices_flips() -> None:
    """Two passes of three is a pass that flipped; incomplete grades are not complete."""
    grade = _grade(label=False, verdicts=(True, False, True))
    assert (grade.verdict, grade.flipped, grade.agrees, grade.complete) == (True, True, False, True)
    assert not _grade(label=True, verdicts=(True, True), errors=1).complete


def test_agreement_counts_majority_verdicts_and_leaves_out_errors() -> None:
    """Confusion counts come from majority verdicts; a grade with errors only counts as one."""
    grades = [
        _grade(True, (True, True, True), source="silver"),
        _grade(False, (False, False, True)),
        _grade(False, (True, True, True)),
        _grade(True, (True, True), errors=1),
        _grade(True, (False, False, False), metric="argument_quality"),
    ]
    row = agreement(grades, "tool_selection", "all")
    assert (row.items, row.tp, row.fn, row.tn, row.fp, row.errors) == (3, 1, 0, 1, 1, 1)
    assert row.tpr is not None and row.tpr.value == 1.0
    assert row.tnr is not None and row.tnr.value == 0.5
    assert row.flip_rate == pytest.approx(1 / 3)
    built = agreement(grades, "tool_selection", "built")
    assert (built.items, built.tpr) == (2, None)


def test_report_has_rows_only_where_grades_exist_and_lists_disagreements() -> None:
    """Per metric: a row per source with grades and one over both; misses built first."""
    grades = [
        _grade(True, (False, False, False), source="silver", item_id="P3-01#aaaa"),
        _grade(False, (True, True, True), item_id="P3-01+swap_order_id"),
        _grade(False, (False, False, False), metric="argument_quality"),
    ]
    report = summarize(
        grades,
        experiment="exp",
        judge={"provider": "openai", "model": "m", "temperature": None},
        prompt_versions={"tool_selection": "v1", "argument_quality": "v2"},
        repeats=3,
    )
    assert [(a.metric, a.source) for a in report.agreements] == [
        ("tool_selection", "silver"),
        ("tool_selection", "built"),
        ("tool_selection", "all"),
        ("argument_quality", "built"),
        ("argument_quality", "all"),
    ]
    assert [g.item_id for g in report.disagreements] == ["P3-01+swap_order_id", "P3-01#aaaa"]
    text = format_report(report)
    assert "tool_selection v1, argument_quality v2" in text
    assert "- tool_selection on P3-01+swap_order_id (built): label fail, verdicts pass" in text
    assert "reason 0" in text
    assert len(json.loads(report.to_json())["grades"]) == 3


def test_counts_show_items_per_source_and_judge_calls() -> None:
    """A dry run shows pass and fail labels per metric and source, and the calls it would make."""
    turn = Turn("q", "a", ())
    items = [
        LabelledTurn("P3-01#a", "P3-01", "a", turn, {"tool_selection": Label(True, "silver")}),
        LabelledTurn(
            "P3-01#b",
            "P3-01",
            "b",
            turn,
            {"tool_selection": Label(False, "human", silver=True)},
        ),
        LabelledTurn(
            "P3-01#a+x",
            "P3-01",
            "a",
            turn,
            {"tool_selection": Label(False, "built"), "argument_quality": Label(True, "built")},
        ),
    ]
    text = format_counts(items, ["tool_selection", "argument_quality"], repeats=3)
    assert "tool_selection         silver     1     1     0" in text
    assert "tool_selection         built      1     0     1" in text
    assert "tool_selection         human      1     0     1" in text
    assert "12 judge calls (3 per item and metric)" in text


def _report_of(grades: list[Grade]) -> str:
    """Summarise grades of ``tool_selection`` and render the report.

    Args:
        grades: The grades.

    Returns:
        The report text.
    """
    report = summarize(
        grades,
        experiment="exp",
        judge={"provider": "openai"},
        prompt_versions={"tool_selection": "v1"},
        repeats=3,
    )
    return format_report(report)


def test_report_has_human_rows() -> None:
    """Human labels get their own row, so readiness can be judged on them alone."""
    grades = [
        _grade(True, (True,) * 3, source="silver", item_id="P3-01#a"),
        _grade(False, (False,) * 3, source="human", item_id="P3-01#b", silver=True),
    ]
    report = summarize(
        grades,
        experiment="exp",
        judge={},
        prompt_versions={"tool_selection": "v1"},
        repeats=3,
    )
    assert [a.source for a in report.agreements] == ["silver", "human", "all"]
    human = agreement(grades, "tool_selection", "human")
    assert (human.items, human.tn, human.tpr) == (1, 1, None)


def test_report_counts_overturned_silver_labels() -> None:
    """Human labels that kept their silver value show how often the reference was wrong."""
    grades = [
        _grade(False, (False,) * 3, source="human", item_id="P5-01#a", silver=True),
        _grade(True, (True,) * 3, source="human", item_id="P5-01#b", silver=True),
        _grade(True, (True,) * 3, source="human", item_id="P5-01#c"),
    ]
    text = _report_of(grades)
    assert "Silver labels checked by a human:" in text
    assert "- tool_selection: 2 reviewed, 1 overturned: P5-01#a" in text


def test_report_without_human_labels_has_no_review_section() -> None:
    """Without reviewed silver labels the review section is left out."""
    assert "checked by a human" not in _report_of([_grade(True, (True,) * 3, source="silver")])


def test_disagreements_list_built_then_human_then_silver() -> None:
    """Misses are ordered by how much they say about the judge."""
    grades = [
        _grade(True, (False,) * 3, source="silver", item_id="P3-01#s"),
        _grade(True, (False,) * 3, source="human", item_id="P3-01#h"),
        _grade(False, (True,) * 3, source="built", item_id="P3-01#s+x"),
    ]
    report = summarize(
        grades, experiment="exp", judge={}, prompt_versions={"tool_selection": "v1"}, repeats=3
    )
    assert [g.source for g in report.disagreements] == ["built", "human", "silver"]


def test_saved_report_round_trips(tmp_path: Path) -> None:
    """A report written with ``--out`` reads back with its experiment, metrics and grades.

    Args:
        tmp_path: Temporary directory for the report.
    """
    grades = [_grade(False, (False, True, False), source="human", item_id="P5-01#a", silver=True)]
    report = summarize(
        grades, experiment="exp", judge={}, prompt_versions={"tool_selection": "v1"}, repeats=3
    )
    path = tmp_path / "calibration.json"
    path.write_text(report.to_json(), encoding="utf-8")
    saved = load_report(path)
    assert (saved.experiment, saved.metrics, saved.grades) == (
        "exp",
        ("tool_selection",),
        (grades[0],),
    )


def test_old_report_is_refused(tmp_path: Path) -> None:
    """A report from before grades recorded their run can't be queued from.

    Args:
        tmp_path: Temporary directory for the report.
    """
    old = {
        "experiment": "exp",
        "prompt_versions": {"tool_selection": "v1"},
        "grades": [
            {
                "item_id": "P3-01#a",
                "case_id": "P3-01",
                "source": "silver",
                "metric": "tool_selection",
                "label": True,
                "verdicts": [True],
                "reasonings": ["ok"],
                "errors": 0,
            }
        ],
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(EvalSetupError, match="run calibrate --out again"):
        load_report(path)
