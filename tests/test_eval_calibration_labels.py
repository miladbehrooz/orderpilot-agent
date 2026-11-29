"""Labels: the annotators' verdicts on stored runs, read from their feedback."""

from pytest_mock import MockerFixture

from evals.calibration import labels as labels_module
from evals.calibration.labels import human_labels, run_items
from evals.calibration.stored import StoredTurn
from evals.evaluators import Turn


def _stored(
    feedback: dict[str, float],
    case_id: str = "P3-01",
    run_id: str = "019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
) -> StoredTurn:
    """Build a stored run with the given feedback.

    Args:
        feedback: Feedback key to score.
        case_id: The run's case.
        run_id: The run's id (a UUIDv7, as LangSmith gives).

    Returns:
        The stored run.
    """
    turn = Turn("Can I return order 7?", "Yes.", ({"role": "user", "content": "q"},))
    return StoredTurn(case_id=case_id, run_id=run_id, turn=turn, feedback=feedback)


def test_run_items_are_the_runs_with_human_labels() -> None:
    """Each run with a human label becomes an item with the annotators' verdicts."""
    items = run_items(
        [
            _stored({"tool_selection_human": 1.0, "argument_quality_human": 0.0}),
            _stored({}, run_id="019a1f08-0b2c-7d3e-8f40-000000000002"),
        ],
        ["tool_selection", "argument_quality"],
    )
    assert [(i.item_id, i.run_id, dict(i.labels)) for i in items] == [
        (
            "P3-01#a1b2c3d4e5f6",
            "019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
            {"tool_selection": True, "argument_quality": False},
        )
    ]


def test_code_metric_feedback_is_not_a_label() -> None:
    """The reference-based metrics' scores no longer label a run; only a human does."""
    stored = _stored({"tool_correctness": 1.0, "argument_correctness": 0.0, "tool_selection": 1.0})
    assert run_items([stored], ["tool_selection", "argument_quality"]) == []


def test_contested_human_label_is_left_out(mocker: MockerFixture) -> None:
    """Annotators who disagree average to neither 0 nor 1: that label is left out, warned.

    Args:
        mocker: Pytest-mock fixture.
    """
    logger = mocker.patch.object(labels_module, "logger", autospec=True)
    stored = _stored({"tool_selection_human": 0.5, "argument_quality_human": 1.0})
    assert human_labels(stored, ["tool_selection", "argument_quality"]) == {
        "argument_quality": True
    }
    logger.warning.assert_called_once()


def test_human_labels_are_read_only_for_the_given_metrics() -> None:
    """Human labels of metrics not being calibrated are not read."""
    stored = _stored({"answer_correctness_human": 1.0})
    assert run_items([stored], ["tool_selection"]) == []


def test_item_ids_stay_unique_for_runs_made_together() -> None:
    """UUIDv7 run ids made close together share their first digits, never their tail."""
    runs = [
        "019a1f08-0b2c-7d3e-8f40-a1b2c3d4e5f6",
        "019a1f08-0b2d-7a11-9c22-0f1e2d3c4b5a",
    ]
    stored = [_stored({"tool_selection_human": 1.0}, run_id=run) for run in runs]
    items = run_items(stored, ["tool_selection"])
    assert len({item.item_id for item in items}) == 2
