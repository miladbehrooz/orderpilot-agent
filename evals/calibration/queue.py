"""Human labels: choose the runs worth labelling and put them in LangSmith annotation queues.

Each judge metric has its own queue (``orderpilot-label-<metric>``) with one required
pass/fail item (``<metric>_human``) and an optional note (``<metric>_human_note``). An
annotator's verdict is stored as feedback on the run, which ``calibrate`` reads back as a
human label (``labels.human_labels``). Built failures are never queued: they are not real
runs, and their label is known by construction. See ``docs/evals.md``, section 6.

Queues hold runs (and threads), never dataset examples. Adding items goes through
``client.annotation_queues.items``, which is async even on the sync ``Client``; the older
``add_runs_to_annotation_queue(run_ids=...)`` is deprecated.
"""

import asyncio
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from langsmith import Client
from langsmith.schemas import FeedbackConfig
from langsmith.types.annotation_queues.item_create_params import Item

from evals.calibration.grading import Grade
from evals.calibration.labels import human_key, note_key, silver_labels
from evals.calibration.stored import StoredTurn

ReviewReason = Literal["disagreement", "agreement_sample", "unlabelled_sample"]
"""Why a run was picked: the judge disagrees with its silver label, it agrees (a sample, to
check the agreements too), or the run has no silver label for the metric (a sample)."""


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
    grades: Sequence[Grade],
    turns: Sequence[StoredTurn],
    metrics: Sequence[str],
    *,
    agreements: int,
    seed: int,
) -> list[ReviewPick]:
    """Choose the runs to label, per metric.

    - every run whose judge verdict differs from its silver label;
    - up to ``agreements`` runs per silver value (pass, then fail) where the judge agrees,
      at most one per case;
    - one run per case among the runs with no silver label for the metric (all of
      ``answer_correctness``).

    The pools are defined on the silver label, whether or not a human label has since
    replaced it, and runs already labelled are dropped *after* sampling. So a second run
    with the same seed picks the same runs and adds nothing new; to label more, raise
    ``agreements`` or change ``seed``.

    Args:
        grades: The grades of a calibration report; built ones are ignored.
        turns: The experiment's stored runs, with their current feedback.
        metrics: Judge metrics to pick for.
        agreements: Agreements to sample per metric and silver value.
        seed: Seed of the samples.

    Returns:
        The picks, per metric in the given order: disagreements, agreement samples, then
        unlabelled samples. Only runs among ``turns`` are picked.
    """
    known = {t.run_id for t in turns}
    picks: list[ReviewPick] = []
    for metric in metrics:
        labelled = {t.run_id for t in turns if human_key(metric) in t.feedback}
        candidates = _metric_picks(grades, turns, metric, agreements, seed)
        picks += [p for p in candidates if p.run_id in known and p.run_id not in labelled]
    return picks


def _metric_picks(
    grades: Sequence[Grade],
    turns: Sequence[StoredTurn],
    metric: str,
    agreements: int,
    seed: int,
) -> list[ReviewPick]:
    """Choose the runs to label for one metric, labelled ones included.

    Args:
        grades: The grades of a calibration report.
        turns: The experiment's stored runs.
        metric: The judge metric.
        agreements: Agreements to sample per silver value.
        seed: Seed of the samples.

    Returns:
        Disagreements, agreement samples, then unlabelled samples.
    """
    judged = [
        (g, silver)
        for g in grades
        if g.metric == metric and g.complete and (silver := _silver_of(g)) is not None
    ]
    picks = [
        ReviewPick(metric, g.run_id, g.case_id, "disagreement")
        for g, silver in judged
        if g.verdict != silver
    ]
    for value in (True, False):
        agreed = [
            ReviewPick(metric, g.run_id, g.case_id, "agreement_sample")
            for g, silver in judged
            if g.verdict == silver == value
        ]
        rng = random.Random(f"{seed}/{metric}/agreement/{value}")
        picks += _one_per_case(agreed, agreements, rng)
    unlabelled = [
        ReviewPick(metric, t.run_id, t.case_id, "unlabelled_sample")
        for t in turns
        if metric not in silver_labels(t)
    ]
    picks += _one_per_case(unlabelled, None, random.Random(f"{seed}/{metric}/unlabelled"))
    return picks


def _silver_of(grade: Grade) -> bool | None:
    """Return the silver label behind a grade, whether or not a human replaced it.

    Args:
        grade: A grade.

    Returns:
        The silver label, or ``None`` for a built item or a run with only a human label.
    """
    return grade.label if grade.source == "silver" else grade.silver


def _one_per_case(
    pool: Sequence[ReviewPick], limit: int | None, rng: random.Random
) -> list[ReviewPick]:
    """Sample picks, at most one per case.

    The pool is sorted by run id before it is shuffled, so the sample doesn't depend on
    the order LangSmith returned the runs in.

    Args:
        pool: The candidates.
        limit: Most picks to return; ``None`` for one per case.
        rng: Seeded random source.

    Returns:
        The sample, in shuffled order.
    """
    shuffled = sorted(pool, key=lambda p: p.run_id)
    rng.shuffle(shuffled)
    cases: set[str] = set()
    sample: list[ReviewPick] = []
    for pick in shuffled:
        if limit is not None and len(sample) >= limit:
            break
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
        "On a fail, say why in the note."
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
]
