"""Human labels: choose the runs worth labelling and put them in LangSmith annotation queues.

Each judge metric has its own queue (``orderpilot-label-<metric>``) with one required
pass/fail item (``<metric>_human``) and an optional note (``<metric>_human_note``). An
annotator's verdict is stored as feedback on the run, which ``calibrate`` reads back as a
human label (``labels.human_labels``). See ``docs/evals.md``, section 6.

Queues hold runs (and threads), never dataset examples. Adding items goes through
``client.annotation_queues.items``, which is async even on the sync ``Client``; the older
``add_runs_to_annotation_queue(run_ids=...)`` is deprecated.
"""

import asyncio
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from langsmith import Client
from langsmith.schemas import FeedbackConfig
from langsmith.types.annotation_queues.item_create_params import Item

from evals.calibration.labels import human_key, note_key
from evals.calibration.stored import StoredTurn
from orderpilot.observability import logger

ReviewReason = Literal["judge_fail", "sample"]
"""Why a run was picked: the experiment's judge failed it at least once, or it is its case's
sampled run among the rest (so the judge's passes and normal turns get checked too)."""


@dataclass(frozen=True, slots=True)
class ReviewPick:
    """A run to label for one metric, and why it was picked.

    Attributes:
        metric: Judge metric.
        run_id: The stored run.
        case_id: Its hand-written case.
        reason: Why it was picked.
    """

    metric: str
    run_id: str
    case_id: str
    reason: ReviewReason


def pick_for_review(
    turns: Sequence[StoredTurn], metrics: Sequence[str], *, seed: int
) -> list[ReviewPick]:
    """Choose the runs to label, per metric, from the judge feedback the experiment holds.

    - every run the experiment's judge failed: its feedback on the metric is below 1, so
      at least one verdict was a fail (an experiment graded again holds an average);
    - one run per case among the rest, seeded. Runs without judge feedback on the metric
      are in this pool, so a metric the experiment never judged gets one run per case.

    The experiment's verdicts may come from an older prompt version; they only decide what
    is queued, never a label. Runs already labelled are dropped *after* sampling, so a
    second run with the same seed picks the same runs and adds nothing new; another
    ``seed`` draws another sample.

    Args:
        turns: The experiment's stored runs, with their current feedback.
        metrics: Judge metrics to pick for.
        seed: Seed of the samples.

    Returns:
        The picks, per metric in the given order: judge fails, then samples.
    """
    picks: list[ReviewPick] = []
    for metric in metrics:
        labelled = {t.run_id for t in turns if human_key(metric) in t.feedback}
        picks += [p for p in _metric_picks(turns, metric, seed) if p.run_id not in labelled]
    return picks


def _metric_picks(turns: Sequence[StoredTurn], metric: str, seed: int) -> list[ReviewPick]:
    """Choose the runs to label for one metric, labelled ones included.

    Args:
        turns: The experiment's stored runs.
        metric: The judge metric.
        seed: Seed of the sample.

    Returns:
        The judge's fails by run id, then one sampled run per case among the rest.
    """
    failed = sorted((t for t in turns if t.feedback.get(metric, 1.0) < 1.0), key=lambda t: t.run_id)
    picks = [ReviewPick(metric, t.run_id, t.case_id, "judge_fail") for t in failed]
    failed_ids = {t.run_id for t in failed}
    rest = [
        ReviewPick(metric, t.run_id, t.case_id, "sample")
        for t in turns
        if t.run_id not in failed_ids
    ]
    return picks + _one_per_case(rest, random.Random(f"{seed}/{metric}/sample"))


def _one_per_case(pool: Sequence[ReviewPick], rng: random.Random) -> list[ReviewPick]:
    """Sample one pick per case.

    The pool is sorted by run id before it is shuffled, so the sample doesn't depend on
    the order LangSmith returned the runs in.

    Args:
        pool: The candidates.
        rng: Seeded random source.

    Returns:
        The sample, in shuffled order.
    """
    shuffled = sorted(pool, key=lambda p: p.run_id)
    rng.shuffle(shuffled)
    cases: set[str] = set()
    sample: list[ReviewPick] = []
    for pick in shuffled:
        if pick.case_id not in cases:
            cases.add(pick.case_id)
            sample.append(pick)
    return sample


def ensure_feedback_configs(client: Client, metrics: Sequence[str]) -> list[str]:
    """Create each metric's pass/fail and note feedback configs, where missing.

    A queue's rubric item needs a feedback config for its key. Pass/fail is categorical,
    with pass scored 1 and fail 0; the note is free text.

    Args:
        client: LangSmith client.
        metrics: Judge metrics.

    Returns:
        The feedback keys created.
    """
    pass_fail: FeedbackConfig = {
        "type": "categorical",
        "categories": [{"value": 1, "label": "pass"}, {"value": 0, "label": "fail"}],
    }
    note: FeedbackConfig = {"type": "freeform"}
    wanted = {human_key(m): pass_fail for m in metrics} | {note_key(m): note for m in metrics}
    existing = {c.feedback_key for c in client.list_feedback_configs(feedback_key=list(wanted))}
    created = [key for key in wanted if key not in existing]
    for key in created:
        client.create_feedback_config(key, feedback_config=wanted[key])
    return created


def queue_name(metric: str) -> str:
    """Return the name of a metric's labelling queue.

    Args:
        metric: Judge metric.

    Returns:
        ``orderpilot-label-<metric>``.
    """
    return f"orderpilot-label-{metric}"


def ensure_queue(client: Client, metric: str, question: str, today: str) -> UUID:
    """Return the id of a metric's queue, creating it with its rubric if it doesn't exist.

    Args:
        client: LangSmith client.
        metric: Judge metric.
        question: The metric's question, shown to annotators.
        today: TODAY of the database the runs were made on, as an ISO date.

    Returns:
        The queue id.
    """
    for queue in client.list_annotation_queues(name=queue_name(metric)):
        return queue.id
    instructions = (
        f"Question: {question}\n"
        f"Today is {today} for every run in this queue; count days from it.\n"
        "Answer this question only; each metric has its own queue.\n"
        "Decide before you open the feedback panel: it shows the judge's verdict.\n"
        f"On a fail, say why in {note_key(metric)}, this metric's own note field: the "
        "general note box names no metric, so it only counts when the run is in no other "
        "labelling queue."
    )
    created = client.create_annotation_queue(
        name=queue_name(metric),
        description=f"Human labels for the {metric} judge (docs/evals.md, section 6).",
        rubric_instructions=instructions,
        rubric_items=[
            {"feedback_key": human_key(metric), "description": question, "is_required": True},
            {
                "feedback_key": note_key(metric),
                "description": "Why the run fails, or anything unusual about it.",
                "is_required": False,
            },
        ],
    )
    return created.id


def queued_run_ids(client: Client, queue_id: UUID) -> set[str]:
    """Return the runs already in a queue, in any review state.

    Args:
        client: LangSmith client.
        queue_id: The queue.

    Returns:
        Their run ids.
    """
    return {str(run.id) for run in client.list_runs_from_annotation_queue(queue_id)}


def read_notes(client: Client, labelled: Mapping[str, Sequence[str]]) -> dict[tuple[str, str], str]:
    """Return the annotators' notes on labelled runs, per metric.

    A note comes from one of two places in the queue:

    - the metric's own note field, ``<metric>_human_note`` (its text is the feedback's
      ``value``, or its ``comment``);
    - LangSmith's built-in note box (feedback key ``note``, text in ``comment``). It names
      no metric and no queue, so it is given to a run's label only when the run has a
      human label for one metric; with several it can't be placed, and a warning says so.

    Several notes on one label (e.g. from two annotators) are joined.

    Args:
        client: LangSmith client.
        labelled: Run id to the judge metrics it has a human label for.

    Returns:
        ``(run id, metric)`` to the note, for each label with a non-empty note.
    """
    if not labelled:
        return {}
    general = "note"
    metrics = {metric for run_metrics in labelled.values() for metric in run_metrics}
    keys = {note_key(metric): metric for metric in sorted(metrics)}
    found: dict[tuple[str, str], list[str]] = {}
    for feedback in client.list_feedback(run_ids=list(labelled), feedback_key=[*keys, general]):
        text = feedback.value if isinstance(feedback.value, str) else feedback.comment
        run_id = str(feedback.run_id)
        if not text or feedback.run_id is None or run_id not in labelled:
            continue
        if feedback.key in keys:
            found.setdefault((run_id, keys[feedback.key]), []).append(text)
        elif feedback.key == general and len(labelled[run_id]) == 1:
            found.setdefault((run_id, labelled[run_id][0]), []).append(text)
        elif feedback.key == general:
            logger.warning(
                "Run {} has a note in the general note box but labels for {}: it can't be "
                "told which metric it is about, so it is left out. Write it in the "
                "metric's own note field instead.",
                run_id,
                ", ".join(labelled[run_id]),
            )
    return {key: " / ".join(texts) for key, texts in found.items()}


def add_runs(client: Client, queue_id: UUID, runs: Sequence[StoredTurn]) -> None:
    """Add runs to a queue.

    Args:
        client: LangSmith client.
        queue_id: The queue.
        runs: The runs to add.
    """
    asyncio.run(_add_runs(client, queue_id, runs))


async def _add_runs(client: Client, queue_id: UUID, runs: Sequence[StoredTurn]) -> None:
    """Add runs to a queue in one request, by their full lookup key where known.

    Args:
        client: LangSmith client.
        queue_id: The queue.
        runs: The runs to add.
    """
    items: list[Item] = []
    for run in runs:
        item: Item = {"item_type": "RUN", "run_id": run.run_id}
        if run.project_id is not None:
            item["project_id"] = run.project_id
        if run.start_time is not None:
            item["start_time"] = run.start_time
        items.append(item)
    await client.annotation_queues.items.create(
        str(queue_id), items=items, extend_trace_retention=True
    )


__all__ = [
    "ReviewPick",
    "ReviewReason",
    "add_runs",
    "ensure_feedback_configs",
    "ensure_queue",
    "pick_for_review",
    "queue_name",
    "queued_run_ids",
    "read_notes",
]
