"""The calibration command: turns, stored runs, grading and ``main``.

No real judge or LangSmith call is made: openevals' judge builders, the judge model and
the experiment read are mocked at their edges.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseChatModel
from langsmith import Client
from langsmith.types.datasets.experiment_run_query_response import ExperimentRunQueryResponse
from langsmith.types.run import FeedbackStats
from langsmith.types.run import Run as QueryRun
from langsmith.utils import LangSmithNotFoundError
from pytest_mock import MockerFixture, MockType

from evals import calibrate as calibrate_module
from evals.calibration import stored as stored_module
from evals.calibration.dataset import JudgeDataset
from evals.calibration.grading import grade_items
from evals.calibration.labels import LabelledTurn
from evals.calibration.stored import load_experiment
from evals.cases import dataset_dir
from evals.errors import EvalSetupError
from evals.evaluators import ArgumentQualityEvaluator, JudgeVerdict, Turn
from evals.evaluators import factory as factory_module
from evals.evaluators.judges import llm_judge as llm_judge_module
from evals.evaluators.judges import trajectory_judge as trajectory_judge_module
from evals.evaluators.judges.contract import contract_fingerprint
from tests.eval_runs import ExampleFactory, RunFactory
from tests.stubs import StubRepository


def test_turn_from_langsmith_reads_question_answer_messages_and_reference(
    make_run: RunFactory, make_example: ExampleFactory
) -> None:
    """A run and its example become the turn the judges grade.

    Args:
        make_run: Run builder.
        make_example: Example builder.
    """
    messages = [{"role": "user", "content": "Can I return order 7?"}]
    example = make_example()
    turn = Turn.from_langsmith(make_run(answer="Yes.", messages=messages), example)
    assert (turn.question, turn.answer, turn.messages) == (
        "Can I return order 7?",
        "Yes.",
        (messages[0],),
    )
    assert turn.reference == example.outputs


@pytest.fixture
def trajectory_judge_fn(mocker: MockerFixture) -> MockType:
    """Mock ``create_trajectory_llm_as_judge`` and return the judge function it builds.

    Args:
        mocker: Pytest-mock fixture.

    Returns:
        The mocked judge callable; it fails every turn unless changed.
    """
    create: MockType = mocker.patch.object(
        trajectory_judge_module, "create_trajectory_llm_as_judge", autospec=True
    )
    judge: MockType = create.return_value
    judge.return_value = {"key": "argument_quality", "score": False, "comment": "Wrong id."}
    return judge


def _item(labels: dict[str, bool], item_id: str = "P3-01#a1b2c3d4e5f6") -> LabelledTurn:
    """Build a labelled item on a minimal turn.

    Args:
        labels: Its human labels.
        item_id: Its id.

    Returns:
        The item.
    """
    turn = Turn("Can I return order 7?", "Yes.", ({"role": "user", "content": "q"},))
    return LabelledTurn(item_id, item_id[:5], turn, labels, run_id="run-1")


def test_grade_items_asks_only_labelled_metrics_with_a_judge(
    mocker: MockerFixture, trajectory_judge_fn: MockType, today: datetime
) -> None:
    """Each labelled metric that has a judge is graded ``repeats`` times; others are not.

    Args:
        mocker: Pytest-mock fixture.
        trajectory_judge_fn: The mocked judge callable.
        today: TODAY of the test shop.
    """
    judge = ArgumentQualityEvaluator(
        mocker.create_autospec(BaseChatModel, instance=True), today, "CONTRACT"
    )
    item = _item({"argument_quality": False, "tool_selection": True})
    (grade,) = grade_items([item], {"argument_quality": judge}, repeats=3)
    assert (grade.metric, grade.label, grade.verdicts) == ("argument_quality", False, (False,) * 3)
    assert (grade.item_id, grade.run_id) == ("P3-01#a1b2c3d4e5f6", "run-1")
    assert grade.reasonings == ("Wrong id.",) * 3
    assert trajectory_judge_fn.call_count == 3
    assert trajectory_judge_fn.call_args.kwargs["outputs"] == list(item.turn.messages)


def test_grade_items_counts_a_failed_judge_call_as_an_error(
    mocker: MockerFixture, trajectory_judge_fn: MockType, today: datetime
) -> None:
    """A judge exception costs one verdict, not the run.

    Args:
        mocker: Pytest-mock fixture.
        trajectory_judge_fn: The mocked judge callable.
        today: TODAY of the test shop.
    """
    trajectory_judge_fn.side_effect = [
        {"key": "argument_quality", "score": True, "comment": "Fine."},
        TimeoutError("judge timed out"),
        {"key": "argument_quality", "score": True, "comment": "Fine."},
    ]
    judge = ArgumentQualityEvaluator(
        mocker.create_autospec(BaseChatModel, instance=True), today, "CONTRACT"
    )
    (grade,) = grade_items([_item({"argument_quality": True})], {"argument_quality": judge}, 3)
    assert (grade.verdicts, grade.errors, grade.complete) == ((True, True), 1, False)


def _row(runs: list[QueryRun], case_id: str = "P3-01") -> ExperimentRunQueryResponse:
    """Build one example row of the experiment-runs query.

    Args:
        runs: The example's runs.
        case_id: The example's case.

    Returns:
        The row.
    """
    return ExperimentRunQueryResponse(
        id=str(uuid4()),
        inputs={"customer_email": "a@example.com", "question": "Can I return order 7?"},
        outputs={"expected_tool_calls": [{"name": "check_return_eligibility", "args": {}}]},
        metadata={"case_id": case_id},
        runs=runs,
    )


def _client(mocker: MockerFixture, metadata: dict[str, Any]) -> MockType:
    """Return a mocked LangSmith client whose experiment has the given metadata.

    Args:
        mocker: Pytest-mock fixture.
        metadata: The experiment's metadata.

    Returns:
        The client.
    """
    client: MockType = mocker.create_autospec(Client, instance=True)
    client.read_project.return_value = mocker.Mock(
        id=uuid4(), reference_dataset_id=uuid4(), extra={"metadata": metadata}
    )
    return client


def test_load_experiment_reads_turns_and_feedback_and_skips_errored_runs(
    mocker: MockerFixture,
) -> None:
    """Each run with outputs becomes a turn with its feedback scores; errored runs don't.

    Args:
        mocker: Pytest-mock fixture.
    """
    started = datetime(2026, 11, 20, 9, 30, tzinfo=UTC)
    good = QueryRun(
        id="run-1",
        project_id="project-1",
        start_time=started,
        outputs={"answer": "Yes.", "messages": [{"role": "user", "content": "q"}]},
        feedback_stats={
            "tool_correctness": FeedbackStats(avg=1.0),
            "notes": FeedbackStats(avg=None),
        },
    )
    failed = QueryRun(id="run-2", error="RecursionError", outputs=None)
    rows = [_row([good, failed])]
    mocker.patch.object(stored_module, "_examples_with_runs", autospec=True, return_value=rows)
    client = _client(
        mocker,
        {"reference_now": "2026-11-12T00:00:00+00:00", "agent_contract_sha": "0123456789ab"},
    )

    experiment = load_experiment(client, "exp")

    assert (experiment.reference_now, experiment.contract_sha) == (
        "2026-11-12T00:00:00+00:00",
        "0123456789ab",
    )
    (stored,) = experiment.turns
    assert (stored.case_id, stored.run_id, dict(stored.feedback)) == (
        "P3-01",
        "run-1",
        {"tool_correctness": 1.0},
    )
    assert (stored.project_id, stored.start_time) == ("project-1", started)
    assert (stored.turn.question, stored.turn.answer) == ("Can I return order 7?", "Yes.")
    assert stored.turn.reference == rows[0].outputs


def test_load_experiment_rejects_an_unknown_experiment(mocker: MockerFixture) -> None:
    """A missing experiment is a setup error naming it.

    Args:
        mocker: Pytest-mock fixture.
    """
    client = mocker.create_autospec(Client, instance=True)
    client.read_project.side_effect = LangSmithNotFoundError("not found")
    with pytest.raises(EvalSetupError, match="'nope'"):
        load_experiment(client, "nope")


def test_examples_with_runs_selects_outputs_errors_and_feedback(
    mocker: MockerFixture,
) -> None:
    """The query asks for the run fields calibration needs and reads every page.

    Args:
        mocker: Pytest-mock fixture.
    """

    async def pages() -> AsyncIterator[str]:
        """Yield two rows, as the async paginator does.

        Yields:
            Row stand-ins.
        """
        for row in ("row-1", "row-2"):
            yield row

    client = mocker.Mock()
    client.datasets.experiment_runs.query.return_value = pages()
    dataset_id, experiment_id = uuid4(), uuid4()

    rows = asyncio.run(stored_module._examples_with_runs(client, dataset_id, experiment_id))

    assert rows == ["row-1", "row-2"]
    args, kwargs = client.datasets.experiment_runs.query.call_args
    assert args == (str(dataset_id),)
    assert kwargs["experiment_ids"] == [str(experiment_id)]
    assert set(kwargs["selects"]) >= {
        "OUTPUTS",
        "ERROR",
        "FEEDBACK_STATS",
        "START_TIME",
        "PROJECT_ID",
    }


def test_parse_args_wants_an_odd_number_of_repeats() -> None:
    """An even count could tie the majority verdict, so it is refused; m1-judges by default."""
    args = calibrate_module.parse_args(["--repeats", "5"])
    assert (args.dataset, args.repeats) == ("m1-judges", 5)
    with pytest.raises(SystemExit):
        calibrate_module.parse_args(["--repeats", "2"])


def test_judge_metrics_default_to_every_judge_and_refuse_code_metrics() -> None:
    """Without ``--metrics`` every LLM judge is calibrated; a code metric is refused."""
    assert calibrate_module.judge_metrics([]) == [
        "answer_correctness",
        "tool_selection",
        "argument_quality",
        "trajectory_efficiency",
    ]
    with pytest.raises(EvalSetupError, match="Not LLM-judge metrics: tool_correctness"):
        calibrate_module.judge_metrics(["tool_correctness"])


def _dataset(contract_sha: str | None = None) -> JudgeDataset:
    """Return a judge dataset with one labelled run and one written turn.

    Args:
        contract_sha: Fingerprint of the contract the run was made under.

    Returns:
        The dataset. The run passes ``tool_selection`` and ``answer_correctness`` and fails
        ``argument_quality``; the written turn fails ``argument_quality``.
    """
    turn = Turn(
        "Can I return order 7?",
        "Yes, until 2026-12-04.",
        ({"role": "user", "content": "Can I return order 7?"},),
        {"expected_outcome": "Yes."},
    )
    run = LabelledTurn(
        "P3-01#a1b2c3d4e5f6",
        "P3-01",
        turn,
        {"tool_selection": True, "argument_quality": False, "answer_correctness": True},
        run_id="019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
        experiment="exp",
        contract_sha=contract_sha,
    )
    written = LabelledTurn(
        "P3-01-wrong-order", "P3-01", turn, {"argument_quality": False}, notes={"x": "y"}
    )
    return JudgeDataset(
        name="m1-judges",
        description="judges",
        reference_now=datetime(2026, 11, 12, tzinfo=UTC),
        items=(run, written),
    )


def test_labelled_for_keeps_the_items_of_the_metrics() -> None:
    """Only items labelled for a selected metric are graded; none at all is an error."""
    items = _dataset().items
    assert [i.item_id for i in calibrate_module.labelled_for(items, ["tool_selection"])] == [
        "P3-01#a1b2c3d4e5f6"
    ]
    assert len(calibrate_module.labelled_for(items, ["argument_quality"])) == 2
    with pytest.raises(EvalSetupError, match=r"No item is labelled for trajectory_efficiency"):
        calibrate_module.labelled_for(items, ["trajectory_efficiency"])


@pytest.mark.parametrize("recorded", [None, "000000000000"])
def test_changed_contract_warns_about_the_run_only(
    mocker: MockerFixture, stub_repo: StubRepository, recorded: str | None
) -> None:
    """A run made under another contract, or an unrecorded one, is named; a written turn not.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository.
        recorded: The contract fingerprint the run recorded.
    """
    logger = mocker.patch.object(calibrate_module, "logger", autospec=True)
    calibrate_module.warn_on_contract_change(_dataset(recorded).items, stub_repo)
    logger.warning.assert_called_once()
    assert logger.warning.call_args.args[1:] == (
        1,
        contract_fingerprint(stub_repo),
        "P3-01#a1b2c3d4e5f6",
    )


def test_same_contract_does_not_warn(mocker: MockerFixture, stub_repo: StubRepository) -> None:
    """A run made under today's contract needs no warning, and written turns never do.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository.
    """
    logger = mocker.patch.object(calibrate_module, "logger", autospec=True)
    dataset = _dataset(contract_fingerprint(stub_repo))
    calibrate_module.warn_on_contract_change(dataset.items, stub_repo)
    logger.warning.assert_not_called()


@pytest.fixture
def offline_main(mocker: MockerFixture, stub_repo: StubRepository) -> MockType:
    """Make ``main`` read the stub dataset and repository instead of the repo files and SQLite.

    The loader is tested on its own (``test_eval_judge_dataset.py``), so it is mocked here.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository with TODAY 2026-11-12.

    Returns:
        The mocked ``load_judge_dataset``.
    """
    mocker.patch.object(
        calibrate_module, "SqliteOrderRepository", autospec=True, return_value=stub_repo
    )
    load: MockType = mocker.patch.object(
        calibrate_module,
        "load_judge_dataset",
        autospec=True,
        return_value=_dataset(contract_fingerprint(stub_repo)),
    )
    return load


def test_dry_run_counts_without_building_a_judge(
    mocker: MockerFixture, offline_main: MockType, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run prints the items and judge calls and never builds the judge.

    Args:
        mocker: Pytest-mock fixture.
        offline_main: The mocked dataset loader.
        capsys: Pytest output capture.
    """
    build_judge = mocker.patch.object(factory_module, "build_judge", autospec=True)
    assert calibrate_module.main(["--dry-run"]) == 0
    build_judge.assert_not_called()
    assert offline_main.call_args.args[0] == dataset_dir("m1-judges")
    out = capsys.readouterr().out
    assert "argument_quality           2     0     2" in out
    assert "12 judge calls (3 per item and metric)" in out


@pytest.mark.usefixtures("offline_main")
def test_main_grades_reports_and_writes_json(
    mocker: MockerFixture,
    trajectory_judge_fn: MockType,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A full run grades every label of every item, prints a block per metric, writes JSON.

    Args:
        mocker: Pytest-mock fixture.
        trajectory_judge_fn: The mocked trajectory judge callable (fails every turn).
        tmp_path: Temporary directory for the JSON report.
        capsys: Pytest output capture.
    """
    mocker.patch.object(
        factory_module,
        "build_judge",
        autospec=True,
        return_value=mocker.create_autospec(BaseChatModel, instance=True),
    )
    answer_judge = mocker.patch.object(llm_judge_module, "create_llm_as_judge", autospec=True)
    answer_judge.return_value.return_value = JudgeVerdict(reasoning="Contradicts.", verdict=False)
    out = tmp_path / "calibration.json"

    assert calibrate_module.main(["--repeats", "1", "--out", str(out)]) == 0

    text = capsys.readouterr().out
    assert "Calibration on m1-judges, 1 verdicts per item" in text
    assert "answer_correctness (v2): 1 items (pass 1, fail 0, 0 of them written)" in text
    assert "argument_quality (v2): 2 items (pass 0, fail 2, 1 of them written)" in text
    grades = json.loads(out.read_text(encoding="utf-8"))["grades"]
    assert sorted((g["item_id"], g["metric"]) for g in grades) == [
        ("P3-01#a1b2c3d4e5f6", "answer_correctness"),
        ("P3-01#a1b2c3d4e5f6", "argument_quality"),
        ("P3-01#a1b2c3d4e5f6", "tool_selection"),
        ("P3-01-wrong-order", "argument_quality"),
    ]


def test_main_reports_a_setup_error(
    offline_main: MockType, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dataset that doesn't load exits with 2 and says why.

    Args:
        offline_main: The mocked dataset loader.
        capsys: Pytest output capture.
    """
    offline_main.side_effect = EvalSetupError("Duplicate item_id P3-01#a1b2c3d4e5f6")
    assert calibrate_module.main([]) == 2
    assert "Duplicate item_id" in capsys.readouterr().err
