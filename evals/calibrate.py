"""Calibrate the LLM judges: ``uv run python -m evals.calibrate [--dataset m1-judges]``.

Grades every turn of the judge dataset (runs labelled in the annotation queues and pulled
with ``evals.annotate pull``, and turns written by hand) without running the agent, and
measures how often each judge agrees with the human labels, and whether it is ready to
gate. Nothing is written to LangSmith. See ``docs/evals.md`` (Judge calibration).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.calibration.dataset import load_judge_dataset
from evals.calibration.grading import grade_items
from evals.calibration.labels import LabelledTurn
from evals.calibration.report import CalibrationReport, format_counts, format_report, summarize
from evals.cases import dataset_dir
from evals.errors import EvalError, EvalSetupError
from evals.evaluators import EvaluatorFactory, LLMJudgeEvaluator
from evals.evaluators.judges.contract import contract_fingerprint
from evals.settings import eval_settings
from orderpilot.errors import OrderPilotError
from orderpilot.observability import logger
from orderpilot.repository import OrderRepository, SqliteOrderRepository
from orderpilot.settings import settings


@dataclass(frozen=True, slots=True)
class CalibrateArgs:
    """What to calibrate, from the command line.

    Attributes:
        dataset: Name of the judge dataset whose turns are graded.
        metrics: Judge metrics to calibrate; empty means every LLM-judge metric.
        repeats: Verdicts per item and metric; odd, so the majority verdict has no tie.
        dry_run: Only count the items and judge calls; build no judge.
        out: File to write the full report to as JSON, if given.
    """

    dataset: str = "m1-judges"
    metrics: tuple[str, ...] = ()
    repeats: int = 3
    dry_run: bool = False
    out: Path | None = None


def parse_args(argv: Sequence[str] | None) -> CalibrateArgs:
    """Parse the command line.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The parsed arguments.
    """

    def _odd(text: str) -> int:
        """Parse a positive odd number.

        Args:
            text: The argument.

        Returns:
            The number.

        Raises:
            argparse.ArgumentTypeError: If it is not a positive odd integer.
        """
        try:
            value = int(text)
        except ValueError:
            value = 0
        if value < 1 or value % 2 == 0:
            raise argparse.ArgumentTypeError(f"must be a positive odd number, got {text!r}")
        return value

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--dataset", default="m1-judges", help="judge dataset to grade (default: m1-judges)"
    )
    parser.add_argument(
        "--metrics", default="", help="comma-separated judge metrics (default: every judge)"
    )
    parser.add_argument(
        "--repeats", type=_odd, default=3, help="verdicts per item and metric (odd, default 3)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="count items and judge calls; call no judge"
    )
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args(argv)
    return CalibrateArgs(
        dataset=args.dataset,
        metrics=tuple(name for name in args.metrics.split(",") if name),
        repeats=args.repeats,
        dry_run=args.dry_run,
        out=args.out,
    )


def judge_metrics(requested: Sequence[str]) -> list[str]:
    """Return the judge metrics to calibrate.

    Args:
        requested: Metric names given with ``--metrics``; empty for every LLM judge.

    Returns:
        ``requested``, or every registered LLM-judge metric in registration order.

    Raises:
        EvalSetupError: If a metric is unknown or not an LLM judge.
    """
    judges = list(EvaluatorFactory.prompt_versions(EvaluatorFactory.metric_names()))
    if not requested:
        return judges
    others = [name for name in requested if name not in EvaluatorFactory.prompt_versions([name])]
    if others:
        raise EvalSetupError(
            f"Not LLM-judge metrics: {', '.join(others)}. Valid: {', '.join(judges)}"
        )
    return list(requested)


def warn_on_contract_change(items: Sequence[LabelledTurn], repo: OrderRepository) -> None:
    """Warn about labelled runs made under another agent contract than the local one.

    The judges are given today's contract. If the rules or tools changed since a run, a
    judge may grade it against rules the agent never had (as with ``is_stuck`` on P1-01).
    Written turns are built from today's tools, so they always match.

    Args:
        items: The labelled turns.
        repo: Repository on the local database.
    """
    local = contract_fingerprint(repo)
    stale = sorted(i.item_id for i in items if not i.written and i.contract_sha != local)
    if stale:
        logger.warning(
            "{} labelled runs ran under another agent contract than the judges now see ({}), "
            "or one not recorded, so a judge may grade them against rules the agent never "
            "had: {}",
            len(stale),
            local,
            ", ".join(stale),
        )


def labelled_for(items: Sequence[LabelledTurn], metrics: Sequence[str]) -> list[LabelledTurn]:
    """Return the items labelled for at least one of the metrics.

    Args:
        items: The judge dataset's items.
        metrics: Judge metrics to calibrate.

    Returns:
        Those items, in dataset order.

    Raises:
        EvalSetupError: If none is labelled for any of the metrics.
    """
    selected = [item for item in items if any(metric in item.labels for metric in metrics)]
    if not selected:
        raise EvalSetupError(
            f"No item is labelled for {', '.join(metrics)}: label runs with "
            "`python -m evals.annotate queue` and `pull`, or write turns by hand"
        )
    return selected


def calibrate(
    items: Sequence[LabelledTurn],
    metrics: Sequence[str],
    repeats: int,
    *,
    dataset: str,
    repo: OrderRepository,
) -> CalibrationReport:
    """Grade the labelled items with the judges and summarise the agreement.

    Args:
        items: The labelled items.
        metrics: Judge metrics to calibrate.
        repeats: Verdicts per item and metric.
        dataset: Name of the judge dataset, for the report.
        repo: Repository on the database the turns were made on.

    Returns:
        The calibration report.

    Raises:
        LLMConfigError: If the judge is not configured.
    """
    judges = {
        evaluator.key: evaluator
        for evaluator in EvaluatorFactory.build(metrics, repo)
        if isinstance(evaluator, LLMJudgeEvaluator)
    }
    grades = grade_items(items, judges, repeats)
    judge = {
        "provider": eval_settings.JUDGE_PROVIDER,
        "model": eval_settings.JUDGE_MODEL,
        "temperature": eval_settings.JUDGE_TEMPERATURE,
    }
    return summarize(
        grades,
        dataset=dataset,
        judge=judge,
        prompt_versions=EvaluatorFactory.prompt_versions(metrics),
        repeats=repeats,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Calibrate the judges from the command line and print the report.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        Process exit code: 0 on success, 2 on a setup or configuration error.
    """
    args = parse_args(argv)
    try:
        metrics = judge_metrics(args.metrics)
        repo = SqliteOrderRepository(settings.DB_PATH)
        dataset = load_judge_dataset(dataset_dir(args.dataset), repo)
        items = labelled_for(dataset.items, metrics)
        warn_on_contract_change(items, repo)
        if args.dry_run:
            print(format_counts(items, metrics, args.repeats))
            return 0
        report = calibrate(items, metrics, args.repeats, dataset=dataset.name, repo=repo)
        if args.out is not None:
            args.out.write_text(report.to_json(), encoding="utf-8")
    except (EvalError, OrderPilotError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "CalibrateArgs",
    "calibrate",
    "judge_metrics",
    "labelled_for",
    "main",
    "parse_args",
    "warn_on_contract_change",
]
