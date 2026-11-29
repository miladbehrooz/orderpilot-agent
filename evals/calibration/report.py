"""Calibration report: agreement of each judge with the human labels, readiness, disagreements."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from evals.calibration.grading import Grade
from evals.calibration.labels import LabelledTurn
from evals.calibration.stats import cohen_kappa, kappa_interval, wilson
from evals.settings import eval_settings


@dataclass(frozen=True, slots=True)
class Rate:
    """A proportion with its 95% Wilson interval.

    Attributes:
        value: The proportion.
        low: Lower bound.
        high: Upper bound.
        n: Number of trials it was computed from.
    """

    value: float
    low: float
    high: float
    n: int

    @classmethod
    def of(cls, successes: int, n: int) -> "Rate | None":
        """Build a rate, or nothing if there were no trials.

        Args:
            successes: Number of successes.
            n: Number of trials.

        Returns:
            The rate, or ``None`` if ``n`` is 0.
        """
        if n == 0:
            return None
        low, high = wilson(successes, n)
        return cls(value=successes / n, low=low, high=high, n=n)


@dataclass(frozen=True, slots=True)
class Readiness:
    """Whether a judge may gate, and the thresholds it missed.

    Attributes:
        ready: ``True`` when every threshold in ``eval_settings`` is met.
        missed: One line per missed threshold.
    """

    ready: bool
    missed: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Agreement:
    """How one judge metric agrees with the human labels.

    "Pass" is the positive class: TPR (recall) is how often the judge passes a turn
    labelled pass, TNR how often it fails a turn labelled fail.

    Attributes:
        metric: Judge metric.
        items: Complete grades (every repeat gave a verdict).
        tp: Labelled pass, judged pass.
        fn: Labelled pass, judged fail.
        tn: Labelled fail, judged fail.
        fp: Labelled fail, judged pass.
        accuracy: Share of items where the judge agrees with the label, or ``None``
            without items.
        precision: Share of the judge's passes labelled pass, or ``None`` without passes.
        fail_precision: Share of the judge's fails labelled fail, or ``None`` without
            fails: how often a gate on this judge would be right to fail a run.
        tpr: True-positive rate (recall), or ``None`` without pass labels.
        tnr: True-negative rate, or ``None`` without fail labels.
        kappa: Cohen's kappa, or ``None`` if undefined.
        kappa_ci: Bootstrap 95% interval of kappa, or ``None``.
        flip_rate: Share of items whose verdicts differed across repeats; ``None`` with a
            single verdict per item, where nothing can flip.
        errors: Grades left out because a judge call failed.
        written_fails: Fail labels that come from turns written by hand, so a reader can
            tell how much of TNR rests on them.
        readiness: Whether the judge meets the thresholds to gate.
    """

    metric: str
    items: int
    tp: int
    fn: int
    tn: int
    fp: int
    accuracy: Rate | None
    precision: Rate | None
    fail_precision: Rate | None
    tpr: Rate | None
    tnr: Rate | None
    kappa: float | None
    kappa_ci: tuple[float, float] | None
    flip_rate: float | None
    errors: int
    written_fails: int
    readiness: Readiness


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """The result of one calibration run.

    Attributes:
        dataset: The judge dataset whose turns were graded.
        judge: Judge provider, model and temperature.
        prompt_versions: Prompt version of each graded judge metric.
        repeats: Verdicts per item and metric.
        agreements: One per graded metric.
        grades: Every grade, for ``--out`` and for review.
    """

    dataset: str
    judge: Mapping[str, Any]
    prompt_versions: Mapping[str, str]
    repeats: int
    agreements: tuple[Agreement, ...]
    grades: tuple[Grade, ...] = field(repr=False)

    @property
    def disagreements(self) -> list[Grade]:
        """Return the complete grades whose majority verdict differs from the label.

        Returns:
            Those grades, by metric and then item.
        """
        missed = [g for g in self.grades if g.complete and not g.agrees]
        return sorted(missed, key=lambda g: (g.metric, g.item_id))

    def to_json(self) -> str:
        """Serialise the whole report, every grade included.

        Returns:
            Indented JSON.
        """
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def agreement(grades: Sequence[Grade], metric: str) -> Agreement:
    """Compute one metric's agreement with its human labels.

    Args:
        grades: Grades of any metrics.
        metric: The judge metric.

    Returns:
        The agreement, from the majority verdict of each complete grade.
    """
    selected = [g for g in grades if g.metric == metric]
    complete = [g for g in selected if g.complete]
    pairs = [(g.label, g.verdict) for g in complete]
    tp = sum(label and verdict for label, verdict in pairs)
    fn = sum(label and not verdict for label, verdict in pairs)
    tn = sum(not label and not verdict for label, verdict in pairs)
    fp = sum(not label and verdict for label, verdict in pairs)
    repeated = [g for g in complete if len(g.verdicts) > 1]
    flip_rate = sum(g.flipped for g in repeated) / len(repeated) if repeated else None
    kappa = cohen_kappa(pairs)
    tpr, tnr = Rate.of(tp, tp + fn), Rate.of(tn, tn + fp)
    return Agreement(
        metric=metric,
        items=len(complete),
        tp=tp,
        fn=fn,
        tn=tn,
        fp=fp,
        accuracy=Rate.of(tp + tn, len(complete)),
        precision=Rate.of(tp, tp + fp),
        fail_precision=Rate.of(tn, tn + fn),
        tpr=tpr,
        tnr=tnr,
        kappa=kappa,
        kappa_ci=kappa_interval(pairs),
        flip_rate=flip_rate,
        errors=len(selected) - len(complete),
        written_fails=sum(g.written and not g.label for g in complete),
        readiness=readiness(kappa, tpr, tnr, flip_rate),
    )


def readiness(
    kappa: float | None, tpr: Rate | None, tnr: Rate | None, flip_rate: float | None
) -> Readiness:
    """Check a judge's agreement against the readiness thresholds in ``eval_settings``.

    A number that couldn't be measured counts as missed: without fail labels there is no
    TNR, and with one verdict per item no flip rate.

    Args:
        kappa: Cohen's kappa, or ``None`` if undefined.
        tpr: True-positive rate, or ``None`` without pass labels.
        tnr: True-negative rate, or ``None`` without fail labels.
        flip_rate: Share of items whose verdicts flipped, or ``None`` with one verdict.

    Returns:
        Whether the judge is ready, and each threshold it missed.
    """
    floor = eval_settings.READY_RATE_LOWER_BOUND
    missed = []
    if kappa is None or kappa < eval_settings.READY_KAPPA:
        shown = "n/a" if kappa is None else f"{kappa:.2f}"
        missed.append(f"kappa {shown} < {eval_settings.READY_KAPPA}")
    for name, rate in (("TPR", tpr), ("TNR", tnr)):
        if rate is None or rate.low < floor:
            shown = "n/a" if rate is None else f"{rate.low:.2f}"
            missed.append(f"{name} lower bound {shown} < {floor}")
    if flip_rate is None or flip_rate > eval_settings.READY_MAX_FLIP_RATE:
        shown = "n/a" if flip_rate is None else f"{flip_rate:.0%}"
        missed.append(f"flips {shown} > {eval_settings.READY_MAX_FLIP_RATE:.0%}")
    return Readiness(ready=not missed, missed=tuple(missed))


def summarize(
    grades: Sequence[Grade],
    *,
    dataset: str,
    judge: Mapping[str, Any],
    prompt_versions: Mapping[str, str],
    repeats: int,
) -> CalibrationReport:
    """Build the report: one agreement per graded metric.

    Args:
        grades: Every grade.
        dataset: The judge dataset graded.
        judge: Judge provider, model and temperature.
        prompt_versions: Prompt version of each graded metric, in report order.
        repeats: Verdicts per item and metric.

    Returns:
        The report. A metric without grades gets no agreement.
    """
    rows = [
        agreement(grades, metric)
        for metric in prompt_versions
        if any(g.metric == metric for g in grades)
    ]
    return CalibrationReport(
        dataset=dataset,
        judge=judge,
        prompt_versions=prompt_versions,
        repeats=repeats,
        agreements=tuple(rows),
        grades=tuple(grades),
    )


def format_report(report: CalibrationReport, reasoning_chars: int = 400) -> str:
    """Render the report as plain text.

    Args:
        report: The report.
        reasoning_chars: How much of the judge's reasoning to show per disagreement.

    Returns:
        A header with the judge, one block per metric with its counts, rates and readiness,
        then each disagreement with the judge's first reasoning and the annotator's note.
    """
    judge = ", ".join(f"{k}={v}" for k, v in report.judge.items())
    lines = [
        f"Calibration on {report.dataset}, {report.repeats} verdicts per item",
        f"judge: {judge}",
    ]
    for a in report.agreements:
        flips = "n/a" if a.flip_rate is None else f"{a.flip_rate:.0%}"
        version = report.prompt_versions.get(a.metric, "?")
        ready = "yes" if a.readiness.ready else "no: " + "; ".join(a.readiness.missed)
        lines += [
            "",
            f"{a.metric} ({version}): {a.items} items (pass {a.tp + a.fn}, fail {a.tn + a.fp}, "
            f"{a.written_fails} of them written), flips {flips}, errors {a.errors}",
            f"  {'confusion':<16} TP {a.tp}   FN {a.fn}   TN {a.tn}   FP {a.fp}",
            f"  {'accuracy':<16} {_rate(a.accuracy)}",
            f"  {'precision':<16} {_rate(a.precision)}",
            f"  {'fail precision':<16} {_rate(a.fail_precision)}",
            f"  {'TPR (recall)':<16} {_rate(a.tpr)}",
            f"  {'TNR':<16} {_rate(a.tnr)}",
            f"  {'kappa':<16} {_kappa(a.kappa, a.kappa_ci)}",
            f"  {'ready':<16} {ready}",
        ]

    disagreements = report.disagreements
    lines += ["", f"Disagreements ({len(disagreements)}):"]
    for g in disagreements:
        verdicts = " ".join("pass" if v else "fail" for v in g.verdicts)
        reasoning = " ".join(g.reasonings[0].split())[:reasoning_chars]
        written = " (written)" if g.written else ""
        lines += [
            f"- {g.metric} on {g.item_id}{written}: label {'pass' if g.label else 'fail'}, "
            f"verdicts {verdicts}",
            f"  judge: {reasoning}",
        ]
        if g.note:
            lines.append(f"  label: {' '.join(g.note.split())}")
    return "\n".join(lines)


def format_counts(items: Sequence[LabelledTurn], metrics: Sequence[str], repeats: int) -> str:
    """Render what a calibration run would grade, without grading it.

    Args:
        items: The labelled items.
        metrics: The judge metrics to grade.
        repeats: Verdicts per item and metric.

    Returns:
        A table of labelled items per metric (pass and fail labels), and the number of
        judge calls.
    """
    header = f"{'metric':<22} {'items':>5} {'pass':>5} {'fail':>5}"
    lines = [header, "-" * len(header)]
    calls = 0
    for metric in metrics:
        labels = [i.labels[metric] for i in items if metric in i.labels]
        if labels:
            calls += len(labels) * repeats
            lines.append(
                f"{metric:<22} {len(labels):>5} {sum(labels):>5} {len(labels) - sum(labels):>5}"
            )
    lines += ["", f"{calls} judge calls ({repeats} per item and metric)"]
    return "\n".join(lines)


def _rate(rate: Rate | None) -> str:
    """Format an optional rate with its interval.

    Args:
        rate: The rate, or ``None``.

    Returns:
        ``0.95 [0.80, 0.99]``, or ``n/a``.
    """
    return "n/a" if rate is None else f"{rate.value:.2f} [{rate.low:.2f}, {rate.high:.2f}]"


def _kappa(kappa: float | None, interval: tuple[float, float] | None) -> str:
    """Format an optional kappa with its interval.

    Args:
        kappa: Kappa, or ``None`` if undefined.
        interval: Its bootstrap interval, or ``None``.

    Returns:
        ``0.81 [0.62, 0.95]``, ``0.81`` without an interval, or ``n/a``.
    """
    if kappa is None:
        return "n/a"
    if interval is None:
        return f"{kappa:.2f}"
    return f"{kappa:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]"


__all__ = [
    "Agreement",
    "CalibrationReport",
    "Rate",
    "Readiness",
    "agreement",
    "format_counts",
    "format_report",
    "readiness",
    "summarize",
]
