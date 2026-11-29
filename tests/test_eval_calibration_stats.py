"""Agreement maths and the calibration report: Wilson, kappa, rates, majority verdicts, flips."""

import json

import pytest
from pytest_mock import MockerFixture

from evals.calibration.grading import Grade
from evals.calibration.labels import LabelledTurn
from evals.calibration.report import (
    CalibrationReport,
    Rate,
    agreement,
    format_counts,
    format_report,
    readiness,
    summarize,
)
from evals.calibration.stats import cohen_kappa, kappa_interval, wilson
from evals.evaluators import Turn
from evals.settings import eval_settings


def _grade(
    label: bool,
    verdicts: tuple[bool, ...],
    metric: str = "tool_selection",
    errors: int = 0,
    item_id: str = "P3-01#a",
    written: bool = False,
    note: str | None = None,
) -> Grade:
    """Build a grade.

    Args:
        label: The human label.
        verdicts: The judge's verdicts.
        metric: Judge metric.
        errors: Failed judge calls.
        item_id: The item.
        written: Whether the turn was written by hand.
        note: The annotator's note.

    Returns:
        The grade, with one reasoning per verdict.
    """
    return Grade(
        item_id=item_id,
        case_id=item_id[:5],
        run_id=f"run-{item_id}",
        metric=metric,
        label=label,
        verdicts=verdicts,
        reasonings=tuple(f"reason {i}" for i in range(len(verdicts))),
        errors=errors,
        written=written,
        note=note,
    )


def _report(grades: list[Grade], repeats: int = 3) -> CalibrationReport:
    """Summarise grades of ``tool_selection`` and ``argument_quality``.

    Args:
        grades: The grades.
        repeats: Verdicts per item and metric.

    Returns:
        The report.
    """
    return summarize(
        grades,
        dataset="m1-judges",
        judge={"provider": "openai", "model": "m", "temperature": None},
        prompt_versions={"tool_selection": "v2", "argument_quality": "v2"},
        repeats=repeats,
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
    grades = [_grade(True, (True,)), _grade(False, (False,), item_id="P3-01#b")]
    row = agreement(grades, "tool_selection")
    assert (row.flip_rate, row.kappa, row.kappa_ci) == (None, 1.0, None)
    assert "flips n/a, errors 0" in format_report(_report(grades, repeats=1))


def test_grade_uses_the_majority_verdict_and_notices_flips() -> None:
    """Two passes of three is a pass that flipped; incomplete grades are not complete."""
    grade = _grade(label=False, verdicts=(True, False, True))
    assert (grade.verdict, grade.flipped, grade.agrees, grade.complete) == (True, True, False, True)
    assert not _grade(label=True, verdicts=(True, True), errors=1).complete


def test_agreement_counts_majority_verdicts_and_leaves_out_errors() -> None:
    """Confusion counts come from majority verdicts; a grade with errors only counts as one."""
    grades = [
        _grade(True, (True, True, True)),
        _grade(False, (False, False, True)),
        _grade(False, (True, True, True)),
        _grade(True, (True, True), errors=1),
        _grade(True, (False, False, False), metric="argument_quality"),
    ]
    row = agreement(grades, "tool_selection")
    assert (row.items, row.tp, row.fn, row.tn, row.fp, row.errors) == (3, 1, 0, 1, 1, 1)
    assert row.flip_rate == pytest.approx(1 / 3)


def test_rates_on_a_hand_computed_table() -> None:
    """TP 6, FN 1, TN 3, FP 2: each rate is its share, with the Wilson interval of that share."""
    grades = (
        [_grade(True, (True,) * 3)] * 6
        + [_grade(True, (False,) * 3)]
        + [_grade(False, (False,) * 3)] * 3
        + [_grade(False, (True,) * 3)] * 2
    )
    row = agreement(grades, "tool_selection")
    expected = {
        "accuracy": (9, 12),
        "precision": (6, 8),
        "fail_precision": (3, 4),
        "tpr": (6, 7),
        "tnr": (3, 5),
    }
    for name, (successes, n) in expected.items():
        low, high = wilson(successes, n)
        assert getattr(row, name) == Rate(successes / n, low, high, n), name


def test_rates_need_their_denominator() -> None:
    """A judge that never fails has no fail precision; no fail labels means no TNR."""
    row = agreement([_grade(True, (True,) * 3), _grade(True, (True,) * 3)], "tool_selection")
    assert (row.fail_precision, row.tnr, row.kappa) == (None, None, None)
    assert row.accuracy is not None and row.accuracy.value == 1.0
    assert row.precision is not None and row.tpr is not None


def test_report_has_one_block_per_graded_metric() -> None:
    """Each metric with grades gets a block with its counts and every rate; others none."""
    grades = [
        _grade(True, (True,) * 3, item_id="P3-01#a"),
        _grade(False, (True,) * 3, item_id="P3-01#b"),
    ]
    report = _report(grades)
    assert [a.metric for a in report.agreements] == ["tool_selection"]
    text = format_report(report)
    assert "Calibration on m1-judges, 3 verdicts per item" in text
    assert (
        "tool_selection (v2): 2 items (pass 1, fail 1, 0 of them written), flips 0%, errors 0"
        in text
    )
    assert "TP 1   FN 0   TN 0   FP 1" in text
    for name in (
        "accuracy",
        "precision",
        "fail precision",
        "TPR (recall)",
        "TNR",
        "kappa",
        "ready",
    ):
        assert f"  {name:<16} " in text
    assert "  fail precision   n/a" in text
    assert "argument_quality (" not in text


def test_disagreements_by_metric_then_item_with_reasoning() -> None:
    """Misses are listed by metric and item, with the judge's first reasoning."""
    grades = [
        _grade(True, (False,) * 3, item_id="P4-01#b"),
        _grade(False, (False,) * 3, item_id="P3-01#z"),
        _grade(True, (False,) * 3, item_id="P3-01#a"),
        _grade(False, (True,) * 3, metric="argument_quality", item_id="P8-01#c"),
    ]
    report = _report(grades)
    assert [(g.metric, g.item_id) for g in report.disagreements] == [
        ("argument_quality", "P8-01#c"),
        ("tool_selection", "P3-01#a"),
        ("tool_selection", "P4-01#b"),
    ]
    text = format_report(report)
    assert "- tool_selection on P3-01#a: label pass, verdicts fail fail fail" in text
    assert "reason 0" in text
    assert len(json.loads(report.to_json())["grades"]) == 4


def test_counts_show_labels_per_metric_and_judge_calls() -> None:
    """A dry run shows pass and fail labels per metric, and the calls it would make."""
    turn = Turn("q", "a", ())
    items = [
        LabelledTurn("P3-01#a", "P3-01", turn, {"tool_selection": True}, run_id="a"),
        LabelledTurn("P3-01-x", "P3-01", turn, {"tool_selection": False, "argument_quality": True}),
    ]
    text = format_counts(items, ["tool_selection", "argument_quality"], repeats=3)
    assert "tool_selection             2     1     1" in text
    assert "argument_quality           1     1     0" in text
    assert "9 judge calls (3 per item and metric)" in text


def _rate(successes: int, n: int) -> Rate:
    """Build a rate with its Wilson interval.

    Args:
        successes: Number of successes.
        n: Number of trials.

    Returns:
        The rate.
    """
    rate = Rate.of(successes, n)
    assert rate is not None
    return rate


def test_judge_meeting_every_threshold_is_ready() -> None:
    """Kappa, both lower bounds and the flip rate inside their thresholds: ready."""
    result = readiness(0.9, _rate(20, 20), _rate(20, 20), 0.05)
    assert (result.ready, result.missed) == (True, ())


@pytest.mark.parametrize(
    ("kappa", "tpr", "tnr", "flips", "missed"),
    [
        (0.7, (20, 20), (20, 20), 0.0, "kappa 0.70 < 0.8"),
        (0.9, (5, 5), (20, 20), 0.0, "TPR lower bound 0.57 < 0.7"),
        (0.9, (20, 20), (5, 5), 0.0, "TNR lower bound 0.57 < 0.7"),
        (0.9, (20, 20), (20, 20), 0.2, "flips 20% > 10%"),
    ],
)
def test_each_missed_threshold_is_named(
    kappa: float,
    tpr: tuple[int, int],
    tnr: tuple[int, int],
    flips: float,
    missed: str,
) -> None:
    """A judge missing one threshold is not ready, and the report says which.

    Args:
        kappa: Cohen's kappa.
        tpr: TPR as successes and trials.
        tnr: TNR as successes and trials.
        flips: The flip rate.
        missed: The only expected missed line.
    """
    result = readiness(kappa, _rate(*tpr), _rate(*tnr), flips)
    assert (result.ready, result.missed) == (False, (missed,))


def test_unmeasured_numbers_count_as_missed() -> None:
    """No fail labels (no TNR, no kappa) and one verdict per item (no flips) are not ready."""
    result = readiness(None, _rate(20, 20), None, None)
    assert result.missed == (
        "kappa n/a < 0.8",
        "TNR lower bound n/a < 0.7",
        "flips n/a > 10%",
    )


def test_thresholds_come_from_eval_settings(mocker: MockerFixture) -> None:
    """The thresholds are settings, so a stricter kappa can be set without a code change.

    Args:
        mocker: Pytest-mock fixture.
    """
    mocker.patch.object(eval_settings, "READY_KAPPA", 0.95)
    result = readiness(0.9, _rate(20, 20), _rate(20, 20), 0.0)
    assert result.missed == ("kappa 0.90 < 0.95",)


def test_report_counts_written_fails_and_shows_notes() -> None:
    """Fails from written turns are counted, and a disagreement shows the annotator's note."""
    grades = [
        _grade(False, (True,) * 3, item_id="P8-01-wrong-item", written=True, note="The shorts."),
        _grade(False, (False,) * 3, item_id="P4-01#b"),
        _grade(True, (True,) * 3, item_id="P4-01#c"),
    ]
    row = agreement(grades, "tool_selection")
    assert row.written_fails == 1
    text = format_report(_report(grades))
    assert "(pass 1, fail 2, 1 of them written)" in text
    assert "- tool_selection on P8-01-wrong-item (written): label fail, verdicts pass" in text
    assert "  label: The shorts." in text
    assert "  ready            no: " in text
