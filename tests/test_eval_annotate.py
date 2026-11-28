"""Human labelling: which runs are picked, how queues are set up, and the annotate command.

No LangSmith call is made: the client is mocked (autospec for the sync methods, an
``AsyncMock`` for the async ``annotation_queues.items`` resource).
"""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from langsmith import Client
from pytest_mock import MockerFixture, MockType

from evals import annotate as annotate_module
from evals.calibrate import judge_metrics
from evals.calibration import queue as queue_module
from evals.calibration.grading import Grade
from evals.calibration.queue import (
    ReviewPick,
    ensure_feedback_configs,
    ensure_queue,
    pick_for_review,
    queued_run_ids,
)
from evals.calibration.report import summarize
from evals.calibration.stored import StoredExperiment, StoredTurn
from evals.evaluators import EvaluatorFactory, Turn
from tests.stubs import StubRepository


def _turn(
    run_id: str, case_id: str = "P4-01", feedback: dict[str, float] | None = None
) -> StoredTurn:
    """Build a stored run whose ``tool_selection`` silver label passes.

    Args:
        run_id: The run.
        case_id: Its case.
        feedback: Extra feedback, e.g. a human label.

    Returns:
        The stored run; its reference expects no tool calls, so it has no
        ``trajectory_efficiency`` label.
    """
    turn = Turn("Can I return order 7?", "Yes.", ({"role": "user", "content": "q"},))
    return StoredTurn(
        case_id=case_id,
        run_id=run_id,
        turn=turn,
        feedback={"tool_correctness": 1.0, **(feedback or {})},
        project_id="project-1",
        start_time=datetime(2026, 11, 20, 9, 30, tzinfo=UTC),
    )


def _grade(
    run_id: str,
    label: bool,
    verdict: bool,
    *,
    case_id: str = "P4-01",
    source: str = "silver",
    silver: bool | None = None,
    metric: str = "tool_selection",
) -> Grade:
    """Build a complete grade with three equal verdicts.

    Args:
        run_id: Its run.
        label: Expected verdict.
        verdict: The judge's verdict.
        case_id: Its case.
        source: Label source.
        silver: The silver label a human label replaced, if any.
        metric: Judge metric.

    Returns:
        The grade.
    """
    return Grade(
        item_id=f"{case_id}#{run_id}",
        case_id=case_id,
        run_id=run_id,
        source=source,  # type: ignore[arg-type]
        metric=metric,
        label=label,
        verdicts=(verdict,) * 3,
        reasonings=("why",) * 3,
        silver=silver,
    )


def test_pick_for_review_takes_every_disagreement() -> None:
    """Every silver disagreement is picked, also several from one case."""
    grades = [
        _grade("r1", True, False),
        _grade("r2", True, False),
        _grade("r3", True, False, case_id="P5-01"),
        _grade("r4", True, True),
    ]
    turns = [_turn("r1"), _turn("r2"), _turn("r3", "P5-01"), _turn("r4")]
    picks = pick_for_review(grades, turns, ["tool_selection"], agreements=0, seed=0)
    assert picks == [
        ReviewPick("tool_selection", "r1", "P4-01", "disagreement"),
        ReviewPick("tool_selection", "r2", "P4-01", "disagreement"),
        ReviewPick("tool_selection", "r3", "P5-01", "disagreement"),
    ]


def test_agreement_sample_is_seeded_and_one_per_case() -> None:
    """Agreements are sampled per silver value, at most one per case, the same per seed."""
    cases = ["P3-01", "P3-01", "P4-01", "P4-01", "P5-01", "P5-01"]
    grades = [_grade(f"r{i}", True, True, case_id=c) for i, c in enumerate(cases)]
    grades.append(_grade("f1", False, False, case_id="P6-01"))
    turns = [_turn(g.run_id, g.case_id) for g in grades]

    picks = pick_for_review(grades, turns, ["tool_selection"], agreements=5, seed=0)

    passes = [p for p in picks if p.run_id != "f1"]
    assert {p.reason for p in picks} == {"agreement_sample"}
    assert sorted(p.case_id for p in passes) == ["P3-01", "P4-01", "P5-01"]
    assert [p.run_id for p in picks if p.case_id == "P6-01"] == ["f1"]
    assert picks == pick_for_review(grades, turns, ["tool_selection"], agreements=5, seed=0)
    two = pick_for_review(grades, turns, ["tool_selection"], agreements=2, seed=0)
    assert len([p for p in two if p.run_id != "f1"]) == 2


def test_unlabelled_metric_samples_one_run_per_case() -> None:
    """A metric with no silver label gets one run per case, without needing a grade."""
    turns = [_turn("a1"), _turn("a2"), _turn("b1", "P5-01")]
    picks = pick_for_review([], turns, ["answer_correctness"], agreements=5, seed=0)
    assert sorted(p.case_id for p in picks) == ["P4-01", "P5-01"]
    assert {p.reason for p in picks} == {"unlabelled_sample"}
    assert pick_for_review([], turns, ["tool_selection"], agreements=5, seed=0) == []


def test_already_labelled_runs_are_not_picked() -> None:
    """A run with a human label for the metric is skipped; its other metrics are not."""
    grades = [_grade("r1", True, False)]
    turns = [_turn("r1", feedback={"tool_selection_human": 1.0})]
    metrics = ["tool_selection", "answer_correctness"]
    picks = pick_for_review(grades, turns, metrics, agreements=5, seed=0)
    assert picks == [ReviewPick("answer_correctness", "r1", "P4-01", "unlabelled_sample")]


def test_rerun_with_same_seed_picks_the_same_runs() -> None:
    """After a sampled run is labelled, a rerun picks the same runs minus that one.

    The calibration run after labelling grades that run against its human label, which
    kept the silver value, so the pools don't change.
    """
    cases = [f"P{n}-01" for n in range(3, 9)]
    grades = [_grade(f"r{i}", True, True, case_id=c) for i, c in enumerate(cases)]
    turns = [_turn(g.run_id, g.case_id) for g in grades]
    first = pick_for_review(grades, turns, ["tool_selection"], agreements=3, seed=7)

    done = first[0].run_id
    relabelled = [
        _grade(g.run_id, True, True, case_id=g.case_id, source="human", silver=True)
        if g.run_id == done
        else g
        for g in grades
    ]
    labelled = [
        _turn(t.run_id, t.case_id, {"tool_selection_human": 1.0}) if t.run_id == done else t
        for t in turns
    ]
    again = pick_for_review(relabelled, labelled, ["tool_selection"], agreements=3, seed=7)
    assert again == first[1:]


def test_built_grades_are_never_picked() -> None:
    """A built item is not a real run, so it never goes into a queue."""
    grades = [_grade("r1", False, True, source="built")]
    assert pick_for_review(grades, [_turn("r1")], ["tool_selection"], agreements=5, seed=0) == []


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


def test_parse_args_refuses_negative_agreements() -> None:
    """Zero agreements is allowed (disagreements only); a negative number is not."""
    report = ["--report", "cal.json"]
    assert annotate_module.parse_args([*report, "--agreements", "0"]).agreements == 0
    with pytest.raises(SystemExit):
        annotate_module.parse_args([*report, "--agreements", "-1"])


@pytest.fixture
def report_file(tmp_path: Path) -> Path:
    """Write a calibration report with one disagreement on run ``r1`` and one agreement.

    Args:
        tmp_path: Temporary directory.

    Returns:
        The report file.
    """
    grades = [_grade("r1", True, False), _grade("r2", True, True, case_id="P5-01")]
    report = summarize(
        grades, experiment="exp", judge={}, prompt_versions={"tool_selection": "v1"}, repeats=3
    )
    path = tmp_path / "calibration.json"
    path.write_text(report.to_json(), encoding="utf-8")
    return path


@pytest.fixture
def offline_annotate(mocker: MockerFixture, stub_repo: StubRepository) -> dict[str, MockType]:
    """Make ``main`` read a stub experiment and repository, and mock every queue write.

    Args:
        mocker: Pytest-mock fixture.
        stub_repo: Stub repository with TODAY 2026-11-12.

    Returns:
        The mocked queue functions by name.
    """
    experiment = StoredExperiment(
        name="exp",
        reference_now="2026-11-12T00:00:00+00:00",
        turns=(_turn("r1"), _turn("r2", "P5-01")),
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
    report_file: Path,
    offline_annotate: dict[str, MockType],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dry run prints the picks and creates no config, queue or item.

    Args:
        report_file: The calibration report.
        offline_annotate: The mocked queue functions.
        capsys: Pytest output capture.
    """
    assert annotate_module.main(["--report", str(report_file), "--dry-run"]) == 0
    for mock in offline_annotate.values():
        mock.assert_not_called()
    out = capsys.readouterr().out
    assert "Runs to label from exp (seed 0):" in out
    (row,) = [line for line in out.splitlines() if line.startswith("tool_selection")]
    assert row.split() == ["tool_selection", "1", "1", "0"]


def test_annotate_adds_only_runs_not_yet_queued(
    report_file: Path,
    offline_annotate: dict[str, MockType],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The disagreement is added; the sampled agreement already in the queue is not.

    Args:
        report_file: The calibration report.
        offline_annotate: The mocked queue functions.
        capsys: Pytest output capture.
    """
    assert annotate_module.main(["--report", str(report_file)]) == 0
    offline_annotate["ensure_feedback_configs"].assert_called_once()
    (_, _, runs) = offline_annotate["add_runs"].call_args.args
    assert [run.run_id for run in runs] == ["r1"]
    assert "orderpilot-label-tool_selection: 1 runs added" in capsys.readouterr().out


def test_annotate_reports_an_old_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A file that isn't a report of this version exits with 2 and says why.

    Args:
        tmp_path: Temporary directory.
        capsys: Pytest output capture.
    """
    path = tmp_path / "old.json"
    path.write_text('{"experiment": "exp"}', encoding="utf-8")
    assert annotate_module.main(["--report", str(path)]) == 2
    assert "run calibrate --out again" in capsys.readouterr().err
