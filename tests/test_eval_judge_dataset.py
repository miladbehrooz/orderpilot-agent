"""The judge dataset: loading and checking items, written turns on the real tools, pulled runs.

Written turns run their calls through the production ToolNode on the test shop database; no
model is called.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pytest_mock import MockerFixture

from evals.calibration import dataset as dataset_module
from evals.calibration import labels as labels_module
from evals.calibration.dataset import (
    RunItem,
    load_judge_dataset,
    merge_runs,
    pulled_items,
    read_meta,
    read_runs,
    read_written,
    write_runs,
)
from evals.calibration.stored import StoredExperiment, StoredTurn
from evals.calibration.written import written_messages
from evals.cases import ToolCallSpec, dataset_dir
from evals.errors import EvalSetupError
from evals.evaluators import Turn
from orderpilot.repository import SqliteOrderRepository
from tests.shop_data import ShopData


def _write(path: Path, data: Any) -> None:
    """Write data as YAML.

    Args:
        path: The file.
        data: What to write.
    """
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def judges_dir(tmp_path: Path, shop: ShopData, mocker: MockerFixture) -> Path:
    """Write a one-case dataset for the test shop's customer, and an empty judge dataset.

    ``dataset_dir`` is patched where the loader looks it up, so ``judges_for: cases`` finds
    the case dataset in ``tmp_path``.

    Args:
        tmp_path: Pytest temporary directory.
        shop: The test shop.
        mocker: Pytest-mock fixture.

    Returns:
        The judge dataset directory, holding only ``dataset.yaml``.
    """
    mocker.patch.object(
        dataset_module, "dataset_dir", autospec=True, side_effect=lambda name: tmp_path / name
    )
    today = shop.today.isoformat()
    cases = tmp_path / "cases"
    cases.mkdir()
    _write(cases / "dataset.yaml", {"description": "cases", "reference_now": today})
    case = {
        "case_id": "P3-01",
        "scenario_id": "P3",
        "splits": ["full"],
        "metrics": ["answer_correctness"],
        "inputs": {"customer_email": "ann.lee@example.com", "question": "Can I return order 108?"},
        "reference": {"expected_outcome": "Yes, until the deadline."},
    }
    _write(cases / "P.yaml", {"cases": [case]})
    judges = tmp_path / "judges"
    judges.mkdir()
    _write(
        judges / "dataset.yaml",
        {"description": "judges", "reference_now": today, "judges_for": "cases"},
    )
    return judges


def _run_item(**changes: Any) -> dict[str, Any]:
    """Return a labelled run item as it appears in ``runs.yaml``.

    Args:
        **changes: Fields to replace.

    Returns:
        The item mapping.
    """
    item = {
        "item_id": "P3-01#a1b2c3d4e5f6",
        "case_id": "P3-01",
        "experiment": "exp",
        "run_id": "019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
        "agent_contract_sha": "0123456789ab",
        "answer": "Yes.",
        "messages": [{"role": "user", "content": "Can I return order 108?"}],
        "labels": {"tool_selection": {"verdict": False, "note": "No eligibility check."}},
    }
    return {**item, **changes}


def _written_item(**changes: Any) -> dict[str, Any]:
    """Return a written item as it appears in ``written.yaml``.

    Args:
        **changes: Fields to replace.

    Returns:
        The item mapping.
    """
    item = {
        "item_id": "P3-01-checks-the-order",
        "case_id": "P3-01",
        "calls": [{"name": "check_return_eligibility", "args": {"order_id": 108}}],
        "answer": "Yes, you can return it.",
        "labels": {"argument_quality": {"verdict": True}},
    }
    return {**item, **changes}


def test_items_load_with_their_cases_question_and_reference(
    judges_dir: Path, shop_repo: SqliteOrderRepository
) -> None:
    """Runs then written turns become labelled turns with the case's question and reference.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
    """
    _write(judges_dir / "runs.yaml", [_run_item()])
    _write(judges_dir / "written.yaml", [_written_item()])
    dataset = load_judge_dataset(judges_dir, shop_repo)
    run, written = dataset.items
    assert (dataset.name, dataset.langsmith_name) == ("judges", "orderpilot-judges")
    assert (run.item_id, run.run_id, run.written) == (
        "P3-01#a1b2c3d4e5f6",
        _run_item()["run_id"],
        False,
    )
    assert (run.experiment, run.contract_sha) == ("exp", "0123456789ab")
    assert dict(run.labels) == {"tool_selection": False}
    assert dict(run.notes) == {"tool_selection": "No eligibility check."}
    assert run.turn.question == "Can I return order 108?"
    assert run.turn.reference["expected_outcome"] == "Yes, until the deadline."
    assert (written.written, written.run_id, written.contract_sha) == (True, None, None)
    assert dict(written.labels) == {"argument_quality": True}
    assert written.turn.reference == run.turn.reference


def test_written_turn_gets_the_real_tool_result(
    shop: ShopData, shop_repo: SqliteOrderRepository
) -> None:
    """Each call is a model step followed by the real tool's result for those arguments.

    Args:
        shop: The test shop.
        shop_repo: Repository on the test shop.
    """
    calls = [
        ToolCallSpec(name="get_order_details", args={"order_id": shop.orders.delivered_recently}),
        ToolCallSpec(
            name="check_return_eligibility", args={"order_id": shop.orders.delivered_recently}
        ),
    ]
    messages = written_messages(shop_repo, shop.customer_id, "Can I return it?", calls, "Yes.")
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[1]["tool_calls"][0]["function"]["name"] == "get_order_details"
    assert messages[2]["tool_call_id"] == messages[1]["tool_calls"][0]["id"]
    assert json.loads(messages[4]["content"])["reason_code"] == "ELIGIBLE"
    assert messages[-1]["content"] == "Yes."


def test_written_call_on_another_customers_order_is_not_found(
    shop: ShopData, shop_repo: SqliteOrderRepository
) -> None:
    """The tools' own refusals come through, so a wrong-order mistake looks as it would live.

    Args:
        shop: The test shop.
        shop_repo: Repository on the test shop.
    """
    call = ToolCallSpec(name="get_order_details", args={"order_id": shop.orders.other_users})
    messages = written_messages(shop_repo, shop.customer_id, "Where is it?", [call], "Sorry.")
    assert json.loads(messages[2]["content"])["reason_code"] == "NOT_FOUND"


def test_written_turn_without_calls_is_the_question_and_answer(
    shop: ShopData, shop_repo: SqliteOrderRepository
) -> None:
    """A turn where the agent only replies has no tool steps.

    Args:
        shop: The test shop.
        shop_repo: Repository on the test shop.
    """
    messages = written_messages(shop_repo, shop.customer_id, "Which order?", [], "Which one?")
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "Which order?"),
        ("assistant", "Which one?"),
    ]


def test_written_question_replaces_the_cases(
    judges_dir: Path, shop_repo: SqliteOrderRepository
) -> None:
    """A written turn can ask another question than its case, e.g. an ambiguous one.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
    """
    _write(judges_dir / "written.yaml", [_written_item(question="Can I return my order?")])
    (item,) = load_judge_dataset(judges_dir, shop_repo).items
    assert item.turn.question == "Can I return my order?"
    assert item.turn.messages[0]["content"] == "Can I return my order?"


@pytest.mark.parametrize(
    ("runs", "written", "error"),
    [
        ([_run_item(), _run_item()], [], "Duplicate item_id P3-01#a1b2c3d4e5f6"),
        ([_run_item(case_id="P9-01", item_id="P9-01#a1b2c3d4e5f6")], [], "unknown case P9-01"),
        ([_run_item(item_id="P4-01#a1b2c3d4e5f6")], [], "must start with its case P3-01"),
        (
            [_run_item(labels={"tool_correctness": {"verdict": True}})],
            [],
            "not LLM judges: \\['tool_correctness'\\]",
        ),
        ([], [_written_item(calls=[{"name": "refund_order"}])], "unknown tool 'refund_order'"),
        (
            [],
            [_written_item(calls=[{"name": "get_order_details", "args": {"runtime": 1}}])],
            "unknown arguments \\['runtime'\\]",
        ),
        ([_run_item(item_id="P3-01-run")], [], "runs.yaml: item P3-01-run"),
        ([], [_written_item(item_id="P3-01#abc")], "written.yaml: item P3-01#abc"),
        ([_run_item(labels={})], [], "runs.yaml: item P3-01#a1b2c3d4e5f6"),
    ],
)
def test_invalid_items_are_refused(
    judges_dir: Path,
    shop_repo: SqliteOrderRepository,
    runs: list[dict[str, Any]],
    written: list[dict[str, Any]],
    error: str,
) -> None:
    """Each check names the item and what is wrong with it.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
        runs: Items of ``runs.yaml``.
        written: Items of ``written.yaml``.
        error: Pattern the error must match.
    """
    _write(judges_dir / "runs.yaml", runs)
    _write(judges_dir / "written.yaml", written)
    with pytest.raises(EvalSetupError, match=error):
        load_judge_dataset(judges_dir, shop_repo)


def test_dataset_for_another_database_build_is_refused(
    judges_dir: Path, shop_repo: SqliteOrderRepository
) -> None:
    """The turns hold absolute dates, so they only fit the DB build they were made on.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
    """
    meta = {"description": "j", "reference_now": "2026-01-01T00:00:00+00:00", "judges_for": "c"}
    _write(judges_dir / "dataset.yaml", meta)
    with pytest.raises(EvalSetupError, match="reference_now"):
        load_judge_dataset(judges_dir, shop_repo)


def test_missing_item_files_are_empty(judges_dir: Path, shop_repo: SqliteOrderRepository) -> None:
    """Before the first pull there is no ``runs.yaml``; the dataset is then just empty.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
    """
    assert load_judge_dataset(judges_dir, shop_repo).items == ()
    (judges_dir / "runs.yaml").write_text("# nothing yet\n", encoding="utf-8")
    assert read_runs(judges_dir) == []


def _experiment(feedback: dict[str, float]) -> StoredExperiment:
    """Return a stored experiment with one run that has the given feedback.

    Args:
        feedback: The run's feedback, e.g. human labels.

    Returns:
        The experiment.
    """
    turn = Turn("Can I return order 108?", "Yes.", ({"role": "user", "content": "q"},))
    stored = StoredTurn(
        case_id="P3-01",
        run_id="019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
        turn=turn,
        feedback=feedback,
    )
    return StoredExperiment(
        name="exp", reference_now=None, turns=(stored,), contract_sha="0123456789ab"
    )


def test_pulled_runs_round_trip_through_the_loader(
    judges_dir: Path, shop_repo: SqliteOrderRepository, mocker: MockerFixture
) -> None:
    """A pulled run keeps its labels, notes and provenance; a contested label is left out.

    Args:
        judges_dir: The judge dataset directory.
        shop_repo: Repository on the test shop.
        mocker: Pytest-mock fixture.
    """
    mocker.patch.object(labels_module, "logger", autospec=True)
    experiment = _experiment(
        {"tool_selection_human": 0.0, "argument_quality_human": 0.5, "tool_correctness": 1.0}
    )
    run_id = experiment.turns[0].run_id
    notes = {(run_id, "tool_selection"): "Skipped the eligibility check."}
    pulled = pulled_items(experiment, ["tool_selection", "argument_quality"], notes)
    write_runs(judges_dir, pulled)
    assert read_runs(judges_dir) == pulled
    (item,) = load_judge_dataset(judges_dir, shop_repo).items
    assert dict(item.labels) == {"tool_selection": False}
    assert dict(item.notes) == {"tool_selection": "Skipped the eligibility check."}
    assert (item.run_id, item.experiment, item.contract_sha) == (run_id, "exp", "0123456789ab")


def test_unlabelled_runs_are_not_pulled() -> None:
    """Only runs with a human label for the given metrics become items."""
    assert pulled_items(_experiment({"tool_selection": 1.0}), ["tool_selection"], {}) == []
    labelled = _experiment({"answer_correctness_human": 1.0})
    assert pulled_items(labelled, ["tool_selection"], {}) == []


def test_merge_replaces_by_id_and_keeps_the_rest() -> None:
    """A pulled item replaces the stored one with its id; items not pulled again stay."""
    old = RunItem.model_validate(_run_item())
    other = RunItem.model_validate(_run_item(item_id="P3-01#000000000001", run_id="r-0"))
    new = RunItem.model_validate(_run_item(labels={"tool_selection": {"verdict": True}}))
    merged = merge_runs([old, other], [new])
    assert merged == [other, new]


def test_runs_file_says_not_to_edit_it(judges_dir: Path) -> None:
    """The written file starts with a header pointing to ``annotate pull``.

    Args:
        judges_dir: The judge dataset directory.
    """
    path = write_runs(judges_dir, [RunItem.model_validate(_run_item())])
    assert path.read_text(encoding="utf-8").startswith("# Labelled runs of the judge dataset")


def test_repo_judge_dataset_parses() -> None:
    """The committed m1-judges files match their schemas (no database needed)."""
    directory = dataset_dir("m1-judges")
    assert read_meta(directory).judges_for == "m1"
    assert read_written(directory)
    read_runs(directory)


def test_repo_judge_dataset_loads(sqlite_repo: SqliteOrderRepository) -> None:
    """The committed m1-judges loads on the real database, written turns built by the tools.

    Args:
        sqlite_repo: Repository on the real database (skips if it isn't built).
    """
    dataset = load_judge_dataset(dataset_dir("m1-judges"), sqlite_repo)
    written = [item for item in dataset.items if item.written]
    assert written
    assert all(item.turn.messages[0]["role"] == "user" for item in written)
