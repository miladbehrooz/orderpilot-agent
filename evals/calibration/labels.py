"""Human labels: an annotator's verdict on a stored run, per judge metric.

Annotators label runs in the LangSmith annotation queues (``evals.annotate``) under the
feedback key ``<metric>_human``; the run's feedback holds their average. Human labels are
the only labels the judges are calibrated against (``docs/evals.md``, section 6).
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from evals.calibration.stored import StoredTurn
from evals.evaluators.turn import Turn
from orderpilot.observability import logger


@dataclass(frozen=True, slots=True)
class LabelledTurn:
    """A stored run with the verdict each judge should give on it.

    Attributes:
        item_id: Stable id, ``P4-01#<run id tail>``. Run ids are UUIDv7, whose first
            digits are a timestamp shared by runs made close together, so the id uses the
            random last 12 digits.
        case_id: Hand-written case id.
        run_id: The stored run.
        turn: The turn to grade.
        labels: Judge metric to the annotators' verdict. Only these metrics are graded.
    """

    item_id: str
    case_id: str
    run_id: str
    turn: Turn
    labels: Mapping[str, bool]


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


def human_labels(stored: StoredTurn, metrics: Iterable[str]) -> dict[str, bool]:
    """Return the annotators' verdicts on a stored run.

    The queue scores pass as 1 and fail as 0, and the run's feedback holds their average.
    An average between the two means annotators disagree: that label is contested and left
    out, with a warning.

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


def run_items(turns: Sequence[StoredTurn], metrics: Iterable[str]) -> list[LabelledTurn]:
    """Return every stored run that has at least one human label.

    Args:
        turns: The stored runs.
        metrics: Judge metrics whose labels to read.

    Returns:
        One labelled turn per labelled run, in the given order.
    """
    metrics = tuple(metrics)
    items = []
    for stored in turns:
        if labels := human_labels(stored, metrics):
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


__all__ = ["LabelledTurn", "human_key", "human_labels", "note_key", "run_items"]
