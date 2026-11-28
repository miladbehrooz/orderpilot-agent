"""Queue runs for human labelling: ``uv run python -m evals.annotate --report <file>``.

Reads a calibration report (``calibrate --out``), picks the runs worth labelling per judge
metric (every silver disagreement, a seeded sample of agreements, and runs with no silver
label), and adds them to that metric's LangSmith annotation queue. Runs already labelled or
already queued are skipped, so running it again adds nothing new. See ``docs/evals.md``
(Judge calibration).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from evals.calibration.queue import (
    ReviewPick,
    ReviewReason,
    add_runs,
    ensure_feedback_configs,
    ensure_queue,
    pick_for_review,
    queue_name,
    queued_run_ids,
)
from evals.calibration.report import load_report
from evals.calibration.stored import load_experiment
from evals.cases import check_reference_now
from evals.client import make_client
from evals.errors import EvalError
from evals.evaluators import EvaluatorFactory
from orderpilot.errors import OrderPilotError
from orderpilot.repository import SqliteOrderRepository
from orderpilot.settings import settings


@dataclass(frozen=True, slots=True)
class AnnotateArgs:
    """What to queue, from the command line.

    Attributes:
        report: Calibration report written by ``calibrate --out``.
        agreements: Agreements to sample per metric and silver value.
        seed: Seed of the samples.
        dry_run: Only print the picks; create and add nothing.
    """

    report: Path
    agreements: int = 5
    seed: int = 0
    dry_run: bool = False


def parse_args(argv: Sequence[str] | None) -> AnnotateArgs:
    """Parse the command line.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The parsed arguments.
    """

    def _count(text: str) -> int:
        """Parse a number that is zero or more.

        Args:
            text: The argument.

        Returns:
            The number.

        Raises:
            argparse.ArgumentTypeError: If it is not a non-negative integer.
        """
        try:
            value = int(text)
        except ValueError:
            value = -1
        if value < 0:
            raise argparse.ArgumentTypeError(f"must be 0 or more, got {text!r}")
        return value

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--report", type=Path, required=True, help="calibration report (calibrate --out)"
    )
    parser.add_argument(
        "--agreements",
        type=_count,
        default=5,
        help="agreements to sample per metric and silver value (default 5)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the samples (default 0)")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the picks; create and add nothing"
    )
    args = parser.parse_args(argv)
    return AnnotateArgs(
        report=args.report, agreements=args.agreements, seed=args.seed, dry_run=args.dry_run
    )


def format_picks(picks: Sequence[ReviewPick], metrics: Sequence[str]) -> str:
    """Render how many runs were picked per metric and reason.

    Args:
        picks: The picks.
        metrics: The metrics, in report order.

    Returns:
        A table with one row per metric and one column per reason.
    """
    reasons = get_args(ReviewReason)
    header = f"{'metric':<22} " + " ".join(f"{reason:>17}" for reason in reasons)
    lines = [header, "-" * len(header)]
    for metric in metrics:
        counts = [sum(p.metric == metric and p.reason == r for p in picks) for r in reasons]
        lines.append(f"{metric:<22} " + " ".join(f"{count:>17}" for count in counts))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Pick runs for labelling and add them to the annotation queues.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        Process exit code: 0 on success, 2 on a setup or configuration error.
    """
    args = parse_args(argv)
    try:
        report = load_report(args.report)
        repo = SqliteOrderRepository(settings.DB_PATH)
        client = make_client()
        experiment = load_experiment(client, report.experiment)
        check_reference_now(
            experiment.reference_now, repo.reference_now(), source=f"Experiment {experiment.name}"
        )
        picks = pick_for_review(
            report.grades,
            experiment.turns,
            report.metrics,
            agreements=args.agreements,
            seed=args.seed,
        )
        print(f"Runs to label from {experiment.name} (seed {args.seed}):")
        print(format_picks(picks, report.metrics))
        if args.dry_run:
            return 0
        ensure_feedback_configs(client, report.metrics)
        questions = EvaluatorFactory.questions(report.metrics)
        today = repo.reference_now().date().isoformat()
        runs = {turn.run_id: turn for turn in experiment.turns}
        for metric in report.metrics:
            queue_id = ensure_queue(client, metric, questions[metric], today)
            queued = queued_run_ids(client, queue_id)
            new = [runs[p.run_id] for p in picks if p.metric == metric and p.run_id not in queued]
            if new:
                add_runs(client, queue_id, new)
            print(f"{queue_name(metric)}: {len(new)} runs added")
    except (EvalError, OrderPilotError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["AnnotateArgs", "format_picks", "main", "parse_args"]
