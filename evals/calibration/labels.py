"""Labelled turns: the verdict each judge should give, and where that verdict comes from.

Labels come from three sources (``docs/evals.md``, section 6):

- **silver:** the code counterparts on a stored run. A disagreement between a judge and its
  silver label is a lead for review, not a judge error by itself: a different path can be
  equally valid, and the reference can be the one that's wrong.
- **built:** a turn changed on purpose (``mutations.py``), labelled by construction.
- **human:** an annotator's verdict on a stored run, from the LangSmith annotation queue
  (feedback key ``<metric>_human``). It replaces the silver label of that run.

Only human labels are ground truth; silver and built labels make them cheap and focused.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from evals.calibration.stored import StoredTurn
from evals.evaluators.messages import tool_calls
from evals.evaluators.turn import Turn
from orderpilot.observability import logger

LabelSource = Literal["silver", "built", "human"]
"""``silver``: a stored run, labelled by the code metrics. ``built``: a turn changed on
purpose, labelled by construction. ``human``: a stored run, labelled by an annotator."""


@dataclass(frozen=True, slots=True)
class Label:
    """The verdict a judge should give on one item for one metric, and where it comes from.

    Attributes:
        value: The expected verdict.
        source: Where it comes from.
        silver: The silver label a human label replaced, if there was one; ``None``
            otherwise. It shows how often the references were wrong.
    """

    value: bool
    source: LabelSource
    silver: bool | None = None


@dataclass(frozen=True, slots=True)
class LabelledTurn:
    """A turn with the verdict each judge should give on it.

    Attributes:
        item_id: Stable id: ``P4-01#<run id tail>`` for a stored run, and
            ``P4-01#<run id tail>+<mutation>`` for a failure built from it. Run ids are
            UUIDv7, whose first digits are a timestamp shared by runs made close together,
            so the id uses the random last 12 digits.
        case_id: Hand-written case id.
        run_id: The stored run; for a built item, the run it was built from.
        turn: The turn to grade.
        labels: Judge metric to its expected verdict. Only these metrics are graded.
    """

    item_id: str
    case_id: str
    run_id: str
    turn: Turn
    labels: Mapping[str, Label]


def human_key(metric: str) -> str:
    """Return the feedback key annotators give their verdict on a metric under.

    Args:
        metric: Judge metric.

    Returns:
        ``<metric>_human``, kept apart from the judge's own ``<metric>`` feedback.
    """
    return f"{metric}_human"


def note_key(metric: str) -> str:
    """Return the feedback key of an annotator's note on a metric.

    Args:
        metric: Judge metric.

    Returns:
        ``<metric>_human_note``.
    """
    return f"{metric}_human_note"


def silver_labels(stored: StoredTurn) -> dict[str, bool]:
    """Return the labels the code counterparts give on a stored run.

    - ``tool_selection`` follows ``tool_correctness``;
    - ``argument_quality`` follows ``argument_correctness``;
    - ``trajectory_efficiency`` passes when the turn makes at most as many tool calls as
      the reference expects. Fewer calls are not inefficient: a missing call fails
      ``tool_selection`` instead.

    The tool calls are counted from the stored turn, as ``step_count`` counts them, so
    experiments recorded before ``step_count`` existed get this label too. The other two
    need the reference matcher, so they come from the run's feedback.

    ``answer_correctness`` has no code counterpart, so it gets no silver label.

    Args:
        stored: The stored run with its feedback.

    Returns:
        Judge metric to label, for each counterpart that has feedback on the run (or, for
        ``trajectory_efficiency``, whose reference expects tool calls).
    """
    feedback = stored.feedback
    labels: dict[str, bool] = {}
    if "tool_correctness" in feedback:
        labels["tool_selection"] = feedback["tool_correctness"] == 1
    if "argument_correctness" in feedback:
        labels["argument_quality"] = feedback["argument_correctness"] == 1
    expected_calls = len(stored.turn.reference.get("expected_tool_calls", []))
    if expected_calls:
        labels["trajectory_efficiency"] = len(tool_calls(stored.turn.messages)) <= expected_calls
    return labels


def human_labels(stored: StoredTurn, metrics: Iterable[str]) -> dict[str, bool]:
    """Return the annotators' verdicts on a stored run.

    The queue scores pass as 1 and fail as 0, and the run's feedback holds their average.
    An average between the two means annotators disagree: that label is contested and left
    out, with a warning. The run's silver label for the metric, if any, then stays.

    Args:
        stored: The stored run with its feedback.
        metrics: Judge metrics to read.

    Returns:
        Judge metric to verdict, for each metric annotators agree on.
    """
    labels: dict[str, bool] = {}
    for metric in metrics:
        score = stored.feedback.get(human_key(metric))
        if score in (0.0, 1.0):
            labels[metric] = score == 1.0
        elif score is not None:
            logger.warning(
                "Annotators disagree on {} for run {} ({}); label left out",
                metric,
                stored.run_id,
                stored.case_id,
            )
    return labels


def resolve(silver: Mapping[str, bool], human: Mapping[str, bool]) -> dict[str, Label]:
    """Merge the labels of one stored run: a human label replaces the silver one.

    Args:
        silver: The run's silver labels.
        human: The run's human labels.

    Returns:
        Judge metric to label. A human label keeps the silver value it replaced.
    """
    labels = {metric: Label(value, "silver") for metric, value in silver.items()}
    for metric, value in human.items():
        labels[metric] = Label(value, "human", silver=silver.get(metric))
    return labels


def run_items(turns: Sequence[StoredTurn], metrics: Iterable[str]) -> list[LabelledTurn]:
    """Label every stored run that has at least one silver or human label.

    A run with only human labels is an item too, e.g. for ``answer_correctness``, which
    has no silver label.

    Args:
        turns: The stored runs.
        metrics: Judge metrics whose human labels to read.

    Returns:
        One labelled turn per labelled run, in the given order.
    """
    metrics = tuple(metrics)
    items = []
    for stored in turns:
        labels = resolve(silver_labels(stored), human_labels(stored, metrics))
        if labels:
            items.append(
                LabelledTurn(
                    item_id=f"{stored.case_id}#{stored.run_id[-12:]}",
                    case_id=stored.case_id,
                    run_id=stored.run_id,
                    turn=stored.turn,
                    labels=labels,
                )
            )
    return items


def base_turns(items: Sequence[LabelledTurn]) -> list[LabelledTurn]:
    """Return, per case, the first run that passes every label.

    Built failures are made from these, so each change starts from a turn known to pass.
    A human fail label rules a run out, even where its silver label passed.

    Args:
        items: The stored runs' items.

    Returns:
        At most one item per case, in first-seen order. A case without a passing run has
        none.
    """
    bases: dict[str, LabelledTurn] = {}
    for item in items:
        if item.case_id not in bases and all(label.value for label in item.labels.values()):
            bases[item.case_id] = item
    return list(bases.values())


__all__ = [
    "Label",
    "LabelSource",
    "LabelledTurn",
    "base_turns",
    "human_key",
    "human_labels",
    "note_key",
    "resolve",
    "run_items",
    "silver_labels",
]
