"""Tool selection: were suitable tools called, in a sensible order? A reference-free judge."""

from evals.evaluators.judges.trajectory_judge import TrajectoryJudgeEvaluator


class ToolSelectionEvaluator(TrajectoryJudgeEvaluator):
    """Evaluator for the ``tool_selection`` metric.

    The judge checks that the tools the agent's contract requires were called, used for
    what they are for, and in an order that works. Arguments and extra calls are other
    metrics. v2 says that a contract rule limiting calls ("call only the eligibility
    tool") is about extra calls too, so it never fails this metric; v1 sometimes read it as
    a requirement (see ``docs/eval-journal.md``). Its reference-based counterpart is
    ``tool_correctness``.
    """

    key = "tool_selection"
    prompt_version = "v2"
    question = (
        "Were suitable tools called in a sensible order, and was none skipped that the answer "
        "relies on?"
    )


__all__ = ["ToolSelectionEvaluator"]
