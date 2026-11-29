"""Human labelling: which runs are picked, how queues are set up, and the annotate command.

No LangSmith call is made: the client is mocked (autospec for the sync methods, an
``AsyncMock`` for the async ``annotation_queues.items`` resource).
"""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from langsmith import Client
from pytest_mock import MockerFixture, MockType

from evals import annotate as annotate_module
from evals.annotate import PullArgs, QueueArgs
from evals.calibrate import judge_metrics
from evals.calibration import queue as queue_module
from evals.calibration.dataset import read_runs
from evals.calibration.queue import (
    ReviewPick,
    ensure_feedback_configs,
    ensure_queue,
    pick_for_review,
    queued_run_ids,
    read_notes,
)
from evals.calibration.stored import StoredExperiment, StoredTurn
from evals.evaluators import EvaluatorFactory, Turn
from tests.stubs import StubRepository


def _turn(
    run_id: str, case_id: str = "P4-01", feedback: dict[str, float] | None = None
) -> StoredTurn:
    """Build a stored run.

    Args:
        run_id: The run.
        case_id: Its case.
        feedback: Its feedback, e.g. the judge's verdict or a human label; none by default.

    Returns:
        The stored run.
    """
    turn = Turn("Can I return order 7?", "Yes.", ({"role": "user", "content": "q"},))
    return StoredTurn(
        case_id=case_id,
        run_id=run_id,
        turn=turn,
        feedback=feedback or {},
        project_id="project-1",
        start_time=datetime(2026, 11, 20, 9, 30, tzinfo=UTC),
    )


def test_every_judge_fail_is_picked() -> None:
    """Every run the judge failed is picked, also several from one case; then one sample.

    A run graded again holds an average, so one fail among passes (0.67) counts too.
    """
    turns = [
        _turn("r2", feedback={"tool_selection": 0.0}),
        _turn("r1", feedback={"tool_selection": 0.67}),
        _turn("r3", "P5-01", {"tool_selection": 0.0}),
        _turn("r4", feedback={"tool_selection": 1.0}),
    ]
    assert pick_for_review(turns, ["tool_selection"], seed=0) == [
        ReviewPick("tool_selection", "r1", "P4-01", "judge_fail"),
        ReviewPick("tool_selection", "r2", "P4-01", "judge_fail"),
        ReviewPick("tool_selection", "r3", "P5-01", "judge_fail"),
        ReviewPick("tool_selection", "r4", "P4-01", "sample"),
    ]


def test_one_sample_per_case_among_the_rest() -> None:
    """Runs the judge passed are sampled one per case, the same for the same seed."""
    cases = ["P3-01", "P3-01", "P4-01", "P4-01", "P5-01", "P5-01"]
    turns = [_turn(f"r{i}", c, {"tool_selection": 1.0}) for i, c in enumerate(cases)]
    picks = pick_for_review(turns, ["tool_selection"], seed=0)
    assert {p.reason for p in picks} == {"sample"}
    assert sorted(p.case_id for p in picks) == ["P3-01", "P4-01", "P5-01"]
    assert picks == pick_for_review(turns, ["tool_selection"], seed=0)


def test_other_seed_draws_another_sample() -> None:
    """A different seed can pick other runs of the same cases."""
    turns = [_turn(f"r{c}{i}", f"P{c}-01") for c in (3, 4) for i in range(5)]
    samples = {tuple(pick_for_review(turns, ["tool_selection"], seed=s)) for s in range(10)}
    assert len(samples) > 1


def test_metric_without_judge_feedback_samples_one_run_per_case() -> None:
    """A metric the experiment never judged gets one run per case, all samples."""
    turns = [_turn("a1"), _turn("a2"), _turn("b1", "P5-01")]
    picks = pick_for_review(turns, ["answer_correctness"], seed=0)
    assert sorted(p.case_id for p in picks) == ["P4-01", "P5-01"]
    assert {p.reason for p in picks} == {"sample"}


def test_already_labelled_runs_are_not_picked() -> None:
    """A run with a human label for the metric is skipped; its other metrics are not."""
    turns = [_turn("r1", feedback={"tool_selection": 0.0, "tool_selection_human": 1.0})]
    picks = pick_for_review(turns, ["tool_selection", "answer_correctness"], seed=0)
    assert picks == [ReviewPick("answer_correctness", "r1", "P4-01", "sample")]


def test_rerun_with_same_seed_picks_the_same_runs() -> None:
    """After a picked run is labelled, a rerun picks the same runs minus that one.

    Labelled runs are dropped after sampling, so a labelled sample is not replaced by
    another run of its case.
    """
    turns = [_turn(f"r{n}{i}", f"P{n}-01") for n in range(3, 9) for i in range(3)]
    first = pick_for_review(turns, ["tool_selection"], seed=7)
    done = first[0].run_id
    labelled = [
        _turn(t.run_id, t.case_id, {"tool_selection_human": 1.0}) if t.run_id == done else t
        for t in turns
    ]
    assert pick_for_review(labelled, ["tool_selection"], seed=7) == first[1:]


def test_feedback_configs_created_only_when_missing(mocker: MockerFixture) -> None:
    """Existing keys are kept; a missing pass/fail key is categorical, a note free text.

    Args:
        mocker: Pytest-mock fixture.
    """
    client = mocker.create_autospec(Client, instance=True)
    client.list_feedback_configs.return_value = [
        mocker.Mock(feedback_key="tool_selection_human"),
        mocker.Mock(feedback_key="tool_selection_human_note"),
    ]
    created = ensure_feedback_configs(client, ["tool_selection", "answer_correctness"])
    assert created == ["answer_correctness_human", "answer_correctness_human_note"]
    configs = {
        c.args[0]: c.kwargs["feedback_config"] for c in client.create_feedback_config.call_args_list
    }
    assert configs["answer_correctness_human"]["type"] == "categorical"
    assert configs["answer_correctness_human"]["categories"] == [
        {"value": 1, "label": "pass"},
        {"value": 0, "label": "fail"},
    ]
    assert configs["answer_correctness_human_note"] == {"type": "freeform"}


def test_existing_queue_is_reused(mocker: MockerFixture) -> None:
    """A queue found by name is used as it is.

    Args:
        mocker: Pytest-mock fixture.
    """
    queue_id = uuid4()
    client = mocker.create_autospec(Client, instance=True)
    client.list_annotation_queues.return_value = [mocker.Mock(id=queue_id)]
    assert ensure_queue(client, "tool_selection", "Q?", "2026-11-12") == queue_id
    client.list_annotation_queues.assert_called_once_with(name="orderpilot-label-tool_selection")
    client.create_annotation_queue.assert_not_called()


def test_new_queue_gets_question_and_today(mocker: MockerFixture) -> None:
    """A new queue asks the metric's question, states TODAY, and requires pass/fail only.

    Args:
        mocker: Pytest-mock fixture.
    """
    client = mocker.create_autospec(Client, instance=True)
    client.list_annotation_queues.return_value = []
    ensure_queue(client, "tool_selection", "Were suitable tools called?", "2026-11-12")
    kwargs = client.create_annotation_queue.call_args.kwargs
    assert kwargs["name"] == "orderpilot-label-tool_selection"
    assert "Question: Were suitable tools called?" in kwargs["rubric_instructions"]
    assert "Today is 2026-11-12" in kwargs["rubric_instructions"]
    assert "say why in tool_selection_human_note" in kwargs["rubric_instructions"]
    assert [(i["feedback_key"], i["is_required"]) for i in kwargs["rubric_items"]] == [
        ("tool_selection_human", True),
        ("tool_selection_human_note", False),
    ]


def test_queued_run_ids_cover_every_review_state(mocker: MockerFixture) -> None:
    """Runs in the queue are read without a status filter, so reviewed ones count too.

    Args:
        mocker: Pytest-mock fixture.
    """
    run_id, queue_id = uuid4(), uuid4()
    client = mocker.create_autospec(Client, instance=True)
    client.list_runs_from_annotation_queue.return_value = [mocker.Mock(id=run_id)]
    assert queued_run_ids(client, queue_id) == {str(run_id)}
    client.list_runs_from_annotation_queue.assert_called_once_with(queue_id)


def test_add_runs_sends_run_keys(mocker: MockerFixture) -> None:
    """Each run is added with its project and start time, so the queue needs no lookup.

    Args:
        mocker: Pytest-mock fixture.
    """
    client = mocker.Mock()
    client.annotation_queues.items.create = mocker.AsyncMock()
    queue_id = uuid4()
    bare = StoredTurn("P5-01", "r2", _turn("r2").turn, {})

    asyncio.run(queue_module._add_runs(client, queue_id, [_turn("r1"), bare]))

    args, kwargs = client.annotation_queues.items.create.call_args
    assert args == (str(queue_id),)
    assert kwargs["extend_trace_retention"] is True
    assert kwargs["items"] == [
        {
            "item_type": "RUN",
            "run_id": "r1",
            "project_id": "project-1",
            "start_time": datetime(2026, 11, 20, 9, 30, tzinfo=UTC),
        },
        {"item_type": "RUN", "run_id": "r2"},
    ]


def test_every_judge_has_a_question() -> None:
    """Annotators are shown each judge metric's question; none is missing or empty."""
    questions = EvaluatorFactory.questions(judge_metrics([]))
    assert list(questions) == judge_metrics([])
    assert all(q.endswith("?") for q in questions.values())


def test_parse_args_needs_the_queue_command() -> None:
    """``queue`` and ``--experiment`` are required; metrics are split on commas."""
    for argv in ([], ["queue"]):
        with pytest.raises(SystemExit):
            annotate_module.parse_args(argv)
    args = annotate_module.parse_args(
        ["queue", "--experiment", "exp", "--metrics", "tool_selection,argument_quality"]
    )
    assert args == QueueArgs("exp", ("tool_selection", "argument_quality"))


@pytest.fixture
def offline_annotate(mocker: MockerFixture, stub_repo: StubRepository) -> dict[str, MockType]:
    """Make ``main`` read a stub experiment and repository, and mock every queue write.

    The experiment's judge failed ``r1`` (P4-01) and passed ``r2`` (P5-01), which is
    already queued.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository with TODAY 2026-11-12.

    Returns:
        The mocked queue functions by name.
    """
    experiment = StoredExperiment(
        name="exp",
        reference_now="2026-11-12T00:00:00+00:00",
        turns=(
            _turn("r1", feedback={"tool_selection": 0.0}),
            _turn("r2", "P5-01", {"tool_selection": 1.0}),
        ),
    )
    mocker.patch.object(annotate_module, "make_client", autospec=True)
    mocker.patch.object(annotate_module, "load_experiment", autospec=True, return_value=experiment)
    mocker.patch.object(
        annotate_module, "SqliteOrderRepository", autospec=True, return_value=stub_repo
    )
    mocks = {
        name: mocker.patch.object(annotate_module, name, autospec=True)
        for name in ("ensure_feedback_configs", "ensure_queue", "queued_run_ids", "add_runs")
    }
    mocks["queued_run_ids"].return_value = {"r2"}
    return mocks


def test_annotate_dry_run_adds_nothing(
    offline_annotate: dict[str, MockType], capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run prints the picks and creates no config, queue or item.

    Args:
        offline_annotate: The mocked queue functions.
        capsys: Pytest output capture.
    """
    argv = ["queue", "--experiment", "exp", "--metrics", "tool_selection", "--dry-run"]
    assert annotate_module.main(argv) == 0
    for mock in offline_annotate.values():
        mock.assert_not_called()
    out = capsys.readouterr().out
    assert "Runs to label from exp (seed 0):" in out
    (row,) = [line for line in out.splitlines() if line.startswith("tool_selection")]
    assert row.split() == ["tool_selection", "1", "1"]


def test_annotate_adds_only_runs_not_yet_queued(
    offline_annotate: dict[str, MockType], capsys: pytest.CaptureFixture[str]
) -> None:
    """The judge's fail is added; the sampled pass already in the queue is not.

    Args:
        offline_annotate: The mocked queue functions.
        capsys: Pytest output capture.
    """
    argv = ["queue", "--experiment", "exp", "--metrics", "tool_selection"]
    assert annotate_module.main(argv) == 0
    offline_annotate["ensure_feedback_configs"].assert_called_once()
    (_, _, runs) = offline_annotate["add_runs"].call_args.args
    assert [run.run_id for run in runs] == ["r1"]
    assert "orderpilot-label-tool_selection: 1 runs added" in capsys.readouterr().out


def test_annotate_refuses_a_code_metric(
    offline_annotate: dict[str, MockType], capsys: pytest.CaptureFixture[str]
) -> None:
    """A metric that isn't an LLM judge exits with 2 and says why.

    Args:
        offline_annotate: The mocked queue functions.
        capsys: Pytest output capture.
    """
    argv = ["queue", "--experiment", "exp", "--metrics", "tool_correctness"]
    assert annotate_module.main(argv) == 2
    assert "Not LLM-judge metrics: tool_correctness" in capsys.readouterr().err
    offline_annotate["add_runs"].assert_not_called()


def test_parse_args_pull_defaults_to_m1_judges() -> None:
    """``pull`` needs an experiment and writes to m1-judges unless told otherwise."""
    assert annotate_module.parse_args(["pull", "--experiment", "exp"]) == PullArgs("exp")
    args = annotate_module.parse_args(["pull", "--experiment", "exp", "--dataset", "x"])
    assert isinstance(args, PullArgs)
    assert args.dataset == "x"


def test_read_notes_takes_the_value_or_the_comment(mocker: MockerFixture) -> None:
    """A metric's note is its value, or its comment; empty notes and other runs are dropped.

    Args:
        mocker: Pytest-mock fixture.
    """
    run_a, run_b = uuid4(), uuid4()
    client = mocker.create_autospec(Client, instance=True)
    client.list_feedback.return_value = [
        mocker.Mock(
            key="tool_selection_human_note", run_id=run_a, value="Wrong tool.", comment=None
        ),
        mocker.Mock(key="argument_quality_human_note", run_id=run_a, value=None, comment="Id."),
        mocker.Mock(key="tool_selection_human_note", run_id=run_b, value="", comment=None),
        mocker.Mock(key="tool_selection_human_note", run_id=uuid4(), value="Other.", comment=None),
    ]
    labelled = {
        str(run_a): ["tool_selection", "argument_quality"],
        str(run_b): ["tool_selection"],
    }
    assert read_notes(client, labelled) == {
        (str(run_a), "tool_selection"): "Wrong tool.",
        (str(run_a), "argument_quality"): "Id.",
    }
    client.list_feedback.assert_called_once_with(
        run_ids=[str(run_a), str(run_b)],
        feedback_key=["argument_quality_human_note", "tool_selection_human_note", "note"],
    )
    assert read_notes(client, {}) == {}


def test_general_note_counts_for_a_run_labelled_for_one_metric(mocker: MockerFixture) -> None:
    """LangSmith's built-in note box names no metric; with one label it can only mean that one.

    Args:
        mocker: Pytest-mock fixture.
    """
    run_id = uuid4()
    client = mocker.create_autospec(Client, instance=True)
    client.list_feedback.return_value = [
        mocker.Mock(key="note", run_id=run_id, value=None, comment="looks good"),
        mocker.Mock(
            key="argument_quality_human_note", run_id=run_id, value="Right id.", comment=None
        ),
    ]
    notes = read_notes(client, {str(run_id): ["argument_quality"]})
    assert notes == {(str(run_id), "argument_quality"): "looks good / Right id."}


def test_general_note_on_a_run_labelled_for_several_metrics_is_left_out(
    mocker: MockerFixture,
) -> None:
    """Which metric a general note is about can't be told, so it is warned about, not guessed.

    Args:
        mocker: Pytest-mock fixture.
    """
    logger = mocker.patch.object(queue_module, "logger", autospec=True)
    run_id = uuid4()
    client = mocker.create_autospec(Client, instance=True)
    client.list_feedback.return_value = [
        mocker.Mock(key="note", run_id=run_id, value=None, comment="looks good")
    ]
    assert read_notes(client, {str(run_id): ["tool_selection", "argument_quality"]}) == {}
    logger.warning.assert_called_once()


@pytest.fixture
def offline_pull(
    mocker: MockerFixture, stub_repo: StubRepository, tmp_path: Path
) -> dict[str, MockType]:
    """Make ``pull`` read a stub experiment and write to a judge dataset in ``tmp_path``.

    The experiment has one run labelled for ``tool_selection`` and one without labels.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository with TODAY 2026-11-12.
        tmp_path: Pytest temporary directory.

    Returns:
        The mocked ``read_notes`` and ``dataset_dir``.
    """
    judges = tmp_path / "m1-judges"
    judges.mkdir()
    meta = {"description": "j", "reference_now": "2026-11-12T00:00:00+00:00", "judges_for": "m1"}
    (judges / "dataset.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    labelled = "019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6"
    experiment = StoredExperiment(
        name="exp",
        reference_now="2026-11-12T00:00:00+00:00",
        turns=(
            _turn(labelled, feedback={"tool_selection_human": 0.0}),
            _turn("019a1f08-0b2c-7d3e-8f40-000000000002", feedback={"tool_selection": 1.0}),
        ),
        contract_sha="0123456789ab",
    )
    mocker.patch.object(annotate_module, "make_client", autospec=True)
    mocker.patch.object(annotate_module, "load_experiment", autospec=True, return_value=experiment)
    mocker.patch.object(
        annotate_module, "SqliteOrderRepository", autospec=True, return_value=stub_repo
    )
    return {
        "read_notes": mocker.patch.object(
            annotate_module,
            "read_notes",
            autospec=True,
            return_value={(labelled, "tool_selection"): "No eligibility check."},
        ),
        "dataset_dir": mocker.patch.object(
            annotate_module, "dataset_dir", autospec=True, return_value=judges
        ),
    }


def test_pull_writes_the_labelled_runs_with_their_notes(
    offline_pull: dict[str, MockType], capsys: pytest.CaptureFixture[str]
) -> None:
    """Labelled runs land in runs.yaml with notes; a second pull updates instead of adding.

    Args:
        offline_pull: The mocked note reader and dataset directory.
        capsys: Pytest output capture.
    """
    argv = ["pull", "--experiment", "exp", "--metrics", "tool_selection"]
    assert annotate_module.main(argv) == 0
    (_, labelled) = offline_pull["read_notes"].call_args.args
    assert labelled == {"019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6": ["tool_selection"]}
    (item,) = read_runs(offline_pull["dataset_dir"].return_value)
    assert (item.item_id, item.experiment, item.agent_contract_sha) == (
        "P4-01#a1b2c3d4e5f6",
        "exp",
        "0123456789ab",
    )
    assert item.labels["tool_selection"].verdict is False
    assert item.labels["tool_selection"].note == "No eligibility check."
    assert "1 items added, 0 updated from exp" in capsys.readouterr().out

    assert annotate_module.main(argv) == 0
    assert "0 items added, 1 updated from exp" in capsys.readouterr().out
    assert len(read_runs(offline_pull["dataset_dir"].return_value)) == 1


def test_pull_refuses_a_judge_dataset_for_another_build(
    offline_pull: dict[str, MockType], capsys: pytest.CaptureFixture[str]
) -> None:
    """Labels pulled into a dataset of another DB build would not fit its dates.

    Args:
        offline_pull: The mocked note reader and dataset directory.
        capsys: Pytest output capture.
    """
    judges = offline_pull["dataset_dir"].return_value
    meta = {"description": "j", "reference_now": "2026-01-01T00:00:00+00:00", "judges_for": "m1"}
    (judges / "dataset.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    assert annotate_module.main(["pull", "--experiment", "exp"]) == 2
    assert "Judge dataset m1-judges was written for" in capsys.readouterr().err
    assert not (judges / "runs.yaml").exists()
