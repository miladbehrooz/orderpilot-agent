"""The judge dataset: human-labelled turns the judges are calibrated against.

The repo is the source of truth (``docs/evals.md``, section 6). A judge dataset directory
(``evals/datasets/m1-judges/``) holds:

- ``dataset.yaml``: ``description``, ``reference_now`` (the DB build the turns were made
  on) and ``judges_for``, the case dataset whose case ids the items name;
- ``runs.yaml``: real runs labelled in an annotation queue, written by ``annotate pull``
  and never edited by hand;
- ``written.yaml``: turns written by hand, mostly the failures real runs rarely produce.
  Only their calls and answer are written; the tool results come from the real tools
  when the dataset loads (``written.py``).

An item has labels for one or more judge metrics; a metric's calibration set is every item
labelled for it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from evals.calibration.labels import LabelledTurn, human_labels, run_item_id
from evals.calibration.stored import StoredExperiment
from evals.calibration.written import written_messages
from evals.cases import (
    EvalCase,
    ToolCallSpec,
    check_reference_now,
    dataset_dir,
    langsmith_dataset_name,
    load_dataset,
    read_yaml,
    tool_parameters,
)
from evals.errors import EvalSetupError
from evals.evaluators import EvaluatorFactory, Turn
from orderpilot.repository import OrderRepository
from orderpilot.tools import build_tools

ItemT = TypeVar("ItemT", bound=BaseModel)
"""An item schema: :class:`RunItem` or :class:`WrittenItem`."""


class LabelSpec(BaseModel):
    """A human verdict on one metric, with the annotator's reason.

    Attributes:
        verdict: Pass (``True``) or fail.
        note: Why, especially for a fail.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: bool
    note: str | None = None


class RunItem(BaseModel):
    """A real run labelled in an annotation queue; written by ``annotate pull`` only.

    Attributes:
        item_id: ``<case_id>#<last 12 hex digits of the run id>``.
        case_id: The case the run answered.
        experiment: The experiment the run belongs to.
        run_id: The LangSmith run.
        agent_contract_sha: The agent contract it ran under, if the experiment recorded it.
        answer: The agent's final reply.
        messages: The turn as the target returned it (OpenAI format).
        labels: Judge metric to its human label.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str = Field(pattern=r"^[A-Z]+\d+-\d{2}#[0-9a-f]{12}$")
    case_id: str
    experiment: str
    run_id: str
    agent_contract_sha: str | None = None
    answer: str
    messages: list[dict[str, Any]] = Field(min_length=1)
    labels: dict[str, LabelSpec] = Field(min_length=1)


class WrittenItem(BaseModel):
    """A turn written by hand; its tool results come from the real tools when it loads.

    Attributes:
        item_id: ``<case_id>-<the mistake>``, e.g. ``P8-01-wrong-item``.
        case_id: The case it is based on, which gives the customer, the question and the
            reference.
        question: Replaces the case's question, e.g. with an ambiguous one; ``None`` keeps it.
        calls: The tool calls, in order, one per model step; empty for a turn without tools.
        answer: The agent's final reply.
        labels: Judge metric to its label, the metrics the turn should still pass included.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str = Field(pattern=r"^[A-Z]+\d+-\d{2}-[a-z0-9]+(-[a-z0-9]+)*$")
    case_id: str
    question: str | None = None
    calls: list[ToolCallSpec] = Field(default_factory=list)
    answer: str
    labels: dict[str, LabelSpec] = Field(min_length=1)


class JudgeDatasetFile(BaseModel):
    """Contents of a judge dataset's ``dataset.yaml``.

    Attributes:
        description: Human-readable description.
        reference_now: TODAY of the DB build the turns were made on.
        judges_for: The case dataset whose case ids the items name, e.g. ``m1``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str
    reference_now: AwareDatetime
    judges_for: str


@dataclass(frozen=True, slots=True)
class JudgeDataset:
    """A loaded judge dataset: every item as a turn ready to grade.

    Attributes:
        name: Directory name, e.g. ``m1-judges``.
        description: Human-readable description.
        reference_now: TODAY of the DB build the turns were made on.
        items: Labelled runs, then written turns, each in file order.
    """

    name: str
    description: str
    reference_now: datetime
    items: tuple[LabelledTurn, ...]

    @property
    def langsmith_name(self) -> str:
        """Return the dataset's name in LangSmith.

        Returns:
            ``orderpilot-<name>``.
        """
        return langsmith_dataset_name(self.name)


def runs_file(directory: Path) -> Path:
    """Return the file ``annotate pull`` writes the labelled runs to.

    Args:
        directory: The judge dataset directory.

    Returns:
        ``<directory>/runs.yaml``.
    """
    return directory / "runs.yaml"


def read_meta(directory: Path) -> JudgeDatasetFile:
    """Read a judge dataset's ``dataset.yaml``.

    Args:
        directory: The judge dataset directory.

    Returns:
        Its description, ``reference_now`` and case dataset.

    Raises:
        EvalSetupError: If the file is missing or doesn't match the schema.
    """
    path = directory / "dataset.yaml"
    if not path.is_file():
        raise EvalSetupError(f"{path} not found")
    try:
        return JudgeDatasetFile.model_validate(read_yaml(path))
    except ValidationError as exc:
        raise EvalSetupError(f"{directory.name}/{path.name}: {exc}") from exc


def read_runs(directory: Path) -> list[RunItem]:
    """Read the labelled runs of a judge dataset.

    Args:
        directory: The judge dataset directory.

    Returns:
        The run items; none if ``runs.yaml`` doesn't exist yet.

    Raises:
        EvalSetupError: If an item doesn't match the schema.
    """
    return _read_items(runs_file(directory), RunItem)


def read_written(directory: Path) -> list[WrittenItem]:
    """Read the turns written by hand of a judge dataset.

    Args:
        directory: The judge dataset directory.

    Returns:
        The written items; none if ``written.yaml`` doesn't exist.

    Raises:
        EvalSetupError: If an item doesn't match the schema.
    """
    return _read_items(directory / "written.yaml", WrittenItem)


def _read_items(path: Path, model: type[ItemT]) -> list[ItemT]:
    """Read and validate a list of items.

    Args:
        path: The YAML file: a list of items, or empty.
        model: The item schema.

    Returns:
        The items; none if the file doesn't exist or is empty.

    Raises:
        EvalSetupError: If the file is not a list or an item doesn't match the schema; the
            message names the file and the item id.
    """
    if not path.is_file():
        return []
    raw = read_yaml(path) or []
    if not isinstance(raw, list):
        raise EvalSetupError(f"{path.name}: expected a list of items")
    items = []
    for entry in raw:
        try:
            items.append(model.model_validate(entry))
        except ValidationError as exc:
            item_id = entry.get("item_id", "<no item_id>") if isinstance(entry, dict) else "?"
            raise EvalSetupError(f"{path.name}: item {item_id}: {exc}") from exc
    return items


def load_judge_dataset(directory: Path, repo: OrderRepository) -> JudgeDataset:
    """Load, check and build a judge dataset.

    Written turns run their calls through the real tools here, so loading needs the
    database the dataset was made on.

    Args:
        directory: The judge dataset directory.
        repo: Repository on the local database.

    Returns:
        The dataset, every item a turn ready to grade.

    Raises:
        EvalSetupError: If the dataset was made on another DB build, two items share an
            id, an item names an unknown case, labels a metric that is not an LLM judge,
            or calls an unknown tool or argument, or a case's customer is unknown.
    """
    meta = read_meta(directory)
    check_reference_now(
        meta.reference_now, repo.reference_now(), source=f"Judge dataset {directory.name}"
    )
    cases = {case.case_id: case for case in load_dataset(dataset_dir(meta.judges_for)).cases}
    runs, written = read_runs(directory), read_written(directory)
    _check_items(runs, written, cases, tool_parameters(build_tools(repo)))
    items = [_run_turn(item, cases[item.case_id]) for item in runs]
    items += [_written_turn(item, cases[item.case_id], repo) for item in written]
    return JudgeDataset(
        name=directory.name,
        description=meta.description,
        reference_now=meta.reference_now,
        items=tuple(items),
    )


def _check_items(
    runs: Sequence[RunItem],
    written: Sequence[WrittenItem],
    cases: Mapping[str, EvalCase],
    params: Mapping[str, set[str]],
) -> None:
    """Check what the schemas can't: unique ids, known cases, judge metrics, real tools.

    Args:
        runs: The labelled runs.
        written: The written turns.
        cases: The case dataset's cases by id.
        params: Each tool's argument names (``tool_parameters``).

    Raises:
        EvalSetupError: On the first item that fails a check.
    """
    judges = set(EvaluatorFactory.prompt_versions(EvaluatorFactory.metric_names()))
    seen: set[str] = set()
    every: list[RunItem | WrittenItem] = [*runs, *written]
    for item in every:
        if item.item_id in seen:
            raise EvalSetupError(f"Duplicate item_id {item.item_id}")
        seen.add(item.item_id)
        if item.case_id not in cases:
            raise EvalSetupError(f"Item {item.item_id} names unknown case {item.case_id}")
        if not item.item_id.startswith(item.case_id):
            raise EvalSetupError(f"Item {item.item_id} must start with its case {item.case_id}")
        others = sorted(set(item.labels) - judges)
        if others:
            raise EvalSetupError(
                f"Item {item.item_id} labels metrics that are not LLM judges: {others}"
            )
    for item in written:
        for call in item.calls:
            if call.name not in params:
                raise EvalSetupError(f"Item {item.item_id} calls unknown tool {call.name!r}")
            unknown = sorted(set(call.args) - params[call.name])
            if unknown:
                raise EvalSetupError(
                    f"Item {item.item_id} calls {call.name} with unknown arguments {unknown}"
                )


def _run_turn(item: RunItem, case: EvalCase) -> LabelledTurn:
    """Build the labelled turn of a labelled run.

    Args:
        item: The run item.
        case: Its case, which gives the question and the reference.

    Returns:
        The labelled turn.
    """
    turn = Turn(
        question=case.inputs.question,
        answer=item.answer,
        messages=tuple(item.messages),
        reference=case.reference.model_dump(mode="json"),
    )
    return LabelledTurn(
        item_id=item.item_id,
        case_id=item.case_id,
        turn=turn,
        labels={metric: label.verdict for metric, label in item.labels.items()},
        run_id=item.run_id,
        notes=_notes(item.labels),
        experiment=item.experiment,
        contract_sha=item.agent_contract_sha,
    )


def _written_turn(item: WrittenItem, case: EvalCase, repo: OrderRepository) -> LabelledTurn:
    """Build the labelled turn of a written item, its calls run through the real tools.

    Args:
        item: The written item.
        case: Its case, which gives the customer, the question and the reference.
        repo: Repository on the local database.

    Returns:
        The labelled turn.

    Raises:
        EvalSetupError: If the case's customer is not in the database.
    """
    user = repo.find_user_by_email(case.inputs.customer_email)
    if user is None:
        raise EvalSetupError(
            f"Item {item.item_id}: unknown customer_email {case.inputs.customer_email!r}"
        )
    question = item.question or case.inputs.question
    messages = written_messages(repo, user.user_id, question, item.calls, item.answer)
    turn = Turn(
        question=question,
        answer=item.answer,
        messages=tuple(messages),
        reference=case.reference.model_dump(mode="json"),
    )
    return LabelledTurn(
        item_id=item.item_id,
        case_id=item.case_id,
        turn=turn,
        labels={metric: label.verdict for metric, label in item.labels.items()},
        notes=_notes(item.labels),
    )


def _notes(labels: Mapping[str, LabelSpec]) -> dict[str, str]:
    """Return the notes of an item's labels.

    Args:
        labels: Judge metric to label.

    Returns:
        Judge metric to note, for the labels that have one.
    """
    return {metric: label.note for metric, label in labels.items() if label.note}


def pulled_items(
    experiment: StoredExperiment,
    metrics: Sequence[str],
    notes: Mapping[tuple[str, str], str],
) -> list[RunItem]:
    """Turn every human-labelled run of an experiment into a run item.

    Args:
        experiment: The stored experiment, with each run's feedback.
        metrics: Judge metrics whose labels to read.
        notes: ``(run id, metric)`` to the annotator's note.

    Returns:
        One item per run with at least one label the annotators agree on.
    """
    items = []
    for stored in experiment.turns:
        if labels := human_labels(stored, metrics):
            items.append(
                RunItem(
                    item_id=run_item_id(stored),
                    case_id=stored.case_id,
                    experiment=experiment.name,
                    run_id=stored.run_id,
                    agent_contract_sha=experiment.contract_sha,
                    answer=stored.turn.answer,
                    messages=list(stored.turn.messages),
                    labels={
                        metric: LabelSpec(verdict=verdict, note=notes.get((stored.run_id, metric)))
                        for metric, verdict in labels.items()
                    },
                )
            )
    return items


def merge_runs(existing: Sequence[RunItem], pulled: Sequence[RunItem]) -> list[RunItem]:
    """Add pulled items to the existing ones, replacing an item with the same id.

    Args:
        existing: The items already in ``runs.yaml``.
        pulled: The items just pulled.

    Returns:
        The merged items, by id. Existing items that weren't pulled again are kept.
    """
    merged = {item.item_id: item for item in existing} | {item.item_id: item for item in pulled}
    return sorted(merged.values(), key=lambda item: item.item_id)


def write_runs(directory: Path, items: Sequence[RunItem]) -> Path:
    """Write the labelled runs of a judge dataset.

    Args:
        directory: The judge dataset directory.
        items: Every run item, already merged.

    Returns:
        The file written.
    """
    header = (
        "# Labelled runs of the judge dataset, written by `python -m evals.annotate pull`.\n"
        "# Don't edit by hand: change the label in LangSmith and pull again.\n"
    )
    body = yaml.safe_dump(
        [item.model_dump(exclude_none=True) for item in items],
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )
    path = runs_file(directory)
    path.write_text(header + body, encoding="utf-8")
    return path


__all__ = [
    "JudgeDataset",
    "JudgeDatasetFile",
    "LabelSpec",
    "RunItem",
    "WrittenItem",
    "load_judge_dataset",
    "merge_runs",
    "pulled_items",
    "read_meta",
    "read_runs",
    "read_written",
    "runs_file",
    "write_runs",
]
