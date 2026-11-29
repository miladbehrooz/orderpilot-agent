"""Human labelling: ``uv run python -m evals.annotate {queue,pull} --experiment <name>``.

- ``queue`` picks the runs worth labelling per judge metric from the judge feedback the
  experiment already holds (every run the judge failed, and one run per case among the
  rest), and adds them to that metric's LangSmith annotation queue. Runs already labelled
  or already queued are skipped, so running it again adds nothing new.
- ``pull`` copies the experiment's human labels, with the annotators' notes, into the judge
  dataset's ``runs.yaml``, where ``calibrate`` reads them.

See ``docs/evals.md`` (Judge calibration).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import get_args

from langsmith import Client

from evals.calibrate import judge_metrics
from evals.calibration.dataset import (
    merge_runs,
    pulled_items,
    read_meta,
    read_runs,
    write_runs,
)
from evals.calibration.labels import human_key
from evals.calibration.queue import (
    ReviewPick,
    ReviewReason,
    add_runs,
    ensure_feedback_configs,
    ensure_queue,
    pick_for_review,
    queue_name,
    queued_run_ids,
    read_notes,
)
from evals.calibration.stored import StoredExperiment, load_experiment
from evals.cases import check_reference_now, dataset_dir
from evals.client import make_client
from evals.errors import EvalError
from evals.evaluators import EvaluatorFactory
from orderpilot.errors import OrderPilotError
from orderpilot.repository import OrderRepository, SqliteOrderRepository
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


@dataclass(frozen=True, slots=True)
class PullArgs:
    """What to pull, from the command line (``annotate pull``).

    Attributes:
        experiment: The experiment whose human labels to pull.
        dataset: The judge dataset to write them to.
        metrics: Judge metrics to pull; empty means every LLM-judge metric.
    """

    experiment: str
    dataset: str = "m1-judges"
    metrics: tuple[str, ...] = ()


def parse_args(argv: Sequence[str] | None) -> QueueArgs | PullArgs:
    """Parse the command line.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The parsed arguments of the ``queue`` or ``pull`` command.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="queue an experiment's runs for labelling")
    pull = commands.add_parser("pull", help="copy an experiment's human labels into the repo")
    for command in (queue, pull):
        command.add_argument("--experiment", required=True, help="the stored experiment")
        command.add_argument(
            "--metrics", default="", help="comma-separated judge metrics (default: every judge)"
        )
    queue.add_argument("--seed", type=int, default=0, help="seed of the samples (default 0)")
    queue.add_argument(
        "--dry-run", action="store_true", help="print the picks; create and add nothing"
    )
    pull.add_argument(
        "--dataset", default="m1-judges", help="judge dataset to write to (default: m1-judges)"
    )
    args = parser.parse_args(argv)
    metrics = tuple(name for name in args.metrics.split(",") if name)
    if args.command == "pull":
        return PullArgs(experiment=args.experiment, dataset=args.dataset, metrics=metrics)
    return QueueArgs(
        experiment=args.experiment, metrics=metrics, seed=args.seed, dry_run=args.dry_run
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


def load_checked_experiment(client: Client, name: str, repo: OrderRepository) -> StoredExperiment:
    """Read a stored experiment made on the local database build.

    Args:
        client: LangSmith client.
        name: Experiment name.
        repo: Repository on the local database.

    Returns:
        The stored experiment.

    Raises:
        EvalSetupError: If there is no such experiment, or it ran on another DB build.
    """
    experiment = load_experiment(client, name)
    check_reference_now(
        experiment.reference_now, repo.reference_now(), source=f"Experiment {experiment.name}"
    )
    return experiment


def queue_runs(args: QueueArgs, client: Client, repo: OrderRepository) -> None:
    """Pick runs for labelling and add them to the annotation queues.

    Args:
        args: The ``queue`` arguments.
        client: LangSmith client.
        repo: Repository on the local database.

    Raises:
        EvalSetupError: If a metric is not an LLM judge, or the experiment is unusable.
    """
    metrics = judge_metrics(args.metrics)
    experiment = load_checked_experiment(client, args.experiment, repo)
    picks = pick_for_review(experiment.turns, metrics, seed=args.seed)
    print(f"Runs to label from {experiment.name} (seed {args.seed}):")
    print(format_picks(picks, metrics))
    if args.dry_run:
        return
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


def pull_labels(args: PullArgs, client: Client, repo: OrderRepository) -> None:
    """Copy an experiment's human labels and notes into the judge dataset's ``runs.yaml``.

    Args:
        args: The ``pull`` arguments.
        client: LangSmith client.
        repo: Repository on the local database.

    Raises:
        EvalSetupError: If a metric is not an LLM judge, the judge dataset is missing or was
            made on another DB build, or the experiment is unusable.
    """
    metrics = judge_metrics(args.metrics)
    directory = dataset_dir(args.dataset)
    meta = read_meta(directory)
    check_reference_now(
        meta.reference_now, repo.reference_now(), source=f"Judge dataset {directory.name}"
    )
    experiment = load_checked_experiment(client, args.experiment, repo)
    labelled = {
        turn.run_id: [metric for metric in metrics if human_key(metric) in turn.feedback]
        for turn in experiment.turns
    }
    labelled = {run_id: labels for run_id, labels in labelled.items() if labels}
    pulled = pulled_items(experiment, metrics, read_notes(client, labelled))
    existing = read_runs(directory)
    known = {item.item_id for item in existing}
    path = write_runs(directory, merge_runs(existing, pulled))
    added = sum(item.item_id not in known for item in pulled)
    print(f"{path}: {added} items added, {len(pulled) - added} updated from {experiment.name}")


def main(argv: Sequence[str] | None = None) -> int:
    """Queue runs for labelling, or pull their labels into the repo.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        Process exit code: 0 on success, 2 on a setup or configuration error.
    """
    args = parse_args(argv)
    try:
        repo = SqliteOrderRepository(settings.DB_PATH)
        client = make_client()
        if isinstance(args, PullArgs):
            pull_labels(args, client, repo)
        else:
            queue_runs(args, client, repo)
    except (EvalError, OrderPilotError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "PullArgs",
    "QueueArgs",
    "format_picks",
    "load_checked_experiment",
    "main",
    "parse_args",
    "pull_labels",
    "queue_runs",
]
