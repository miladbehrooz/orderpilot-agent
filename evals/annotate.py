"""Queue runs for human labelling: ``uv run python -m evals.annotate queue --experiment <name>``.

Picks the runs worth labelling per judge metric from the judge feedback the experiment
already holds (every run the judge failed, and one run per case among the rest), and adds
them to that metric's LangSmith annotation queue. Runs already labelled or already queued
are skipped, so running it again adds nothing new. See ``docs/evals.md`` (Judge calibration).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import get_args

from evals.calibrate import judge_metrics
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
from evals.calibration.stored import load_experiment
from evals.cases import check_reference_now
from evals.client import make_client
from evals.errors import EvalError
from evals.evaluators import EvaluatorFactory
from orderpilot.errors import OrderPilotError
from orderpilot.repository import SqliteOrderRepository
from orderpilot.settings import settings


@dataclass(frozen=True, slots=True)
class QueueArgs:
    """What to queue, from the command line (``annotate queue``).

    Attributes:
        experiment: The experiment whose runs to queue.
        metrics: Judge metrics to queue for; empty means every LLM-judge metric.
        seed: Seed of the samples.
        dry_run: Only print the picks; create and add nothing.
    """

    experiment: str
    metrics: tuple[str, ...] = ()
    seed: int = 0
    dry_run: bool = False


def parse_args(argv: Sequence[str] | None) -> QueueArgs:
    """Parse the command line.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The parsed arguments of the ``queue`` command.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="queue an experiment's runs for labelling")
    queue.add_argument("--experiment", required=True, help="experiment whose runs to queue")
    queue.add_argument(
        "--metrics", default="", help="comma-separated judge metrics (default: every judge)"
    )
    queue.add_argument("--seed", type=int, default=0, help="seed of the samples (default 0)")
    queue.add_argument(
        "--dry-run", action="store_true", help="print the picks; create and add nothing"
    )
    args = parser.parse_args(argv)
    return QueueArgs(
        experiment=args.experiment,
        metrics=tuple(name for name in args.metrics.split(",") if name),
        seed=args.seed,
        dry_run=args.dry_run,
    )


def format_picks(picks: Sequence[ReviewPick], metrics: Sequence[str]) -> str:
    """Render how many runs were picked per metric and reason.

    Args:
        picks: The picks.
        metrics: The metrics, in the order picked.

    Returns:
        A table with one row per metric and one column per reason.
    """
    reasons = get_args(ReviewReason)
    header = f"{'metric':<22} " + " ".join(f"{reason:>10}" for reason in reasons)
    lines = [header, "-" * len(header)]
    for metric in metrics:
        counts = [sum(p.metric == metric and p.reason == r for p in picks) for r in reasons]
        lines.append(f"{metric:<22} " + " ".join(f"{count:>10}" for count in counts))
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
        metrics = judge_metrics(args.metrics)
        repo = SqliteOrderRepository(settings.DB_PATH)
        client = make_client()
        experiment = load_experiment(client, args.experiment)
        check_reference_now(
            experiment.reference_now, repo.reference_now(), source=f"Experiment {experiment.name}"
        )
        picks = pick_for_review(experiment.turns, metrics, seed=args.seed)
        print(f"Runs to label from {experiment.name} (seed {args.seed}):")
        print(format_picks(picks, metrics))
        if args.dry_run:
            return 0
        ensure_feedback_configs(client, metrics)
        questions = EvaluatorFactory.questions(metrics)
        today = repo.reference_now().date().isoformat()
        runs = {turn.run_id: turn for turn in experiment.turns}
        for metric in metrics:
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


__all__ = ["QueueArgs", "format_picks", "main", "parse_args"]
