"""Evaluator factory: builds the evaluator of each metric from a registry, like ``LLMFactory``.

To add a metric, write an :class:`~evals.evaluators.base.Evaluator` subclass whose ``key`` is
the metric's name, and register it in ``_REGISTRY``.
"""

from collections.abc import Sequence
from typing import ClassVar

from evals.errors import EvalSetupError
from evals.evaluators.base import Evaluator
from evals.evaluators.code.argument_correctness import ArgumentCorrectnessEvaluator
from evals.evaluators.code.reason_code import ReasonCodeEvaluator
from evals.evaluators.code.step_count import StepCountEvaluator
from evals.evaluators.code.tool_correctness import ToolCorrectnessEvaluator
from evals.evaluators.judges.answer_correctness import AnswerCorrectnessEvaluator
from evals.evaluators.judges.argument_quality import ArgumentQualityEvaluator
from evals.evaluators.judges.contract import agent_contract
from evals.evaluators.judges.llm_judge import LLMJudgeEvaluator
from evals.evaluators.judges.tool_selection import ToolSelectionEvaluator
from evals.evaluators.judges.trajectory_efficiency import TrajectoryEfficiencyEvaluator
from evals.evaluators.judges.trajectory_judge import TrajectoryJudgeEvaluator
from evals.judge import build_judge
from orderpilot.repository import OrderRepository


class EvaluatorFactory:
    """Creates the evaluators of the given metrics; the judge is built only if one needs it."""

    _REGISTRY: ClassVar[dict[str, type[Evaluator]]] = {
        AnswerCorrectnessEvaluator.key: AnswerCorrectnessEvaluator,
        ToolCorrectnessEvaluator.key: ToolCorrectnessEvaluator,
        ArgumentCorrectnessEvaluator.key: ArgumentCorrectnessEvaluator,
        ReasonCodeEvaluator.key: ReasonCodeEvaluator,
        StepCountEvaluator.key: StepCountEvaluator,
        ToolSelectionEvaluator.key: ToolSelectionEvaluator,
        ArgumentQualityEvaluator.key: ArgumentQualityEvaluator,
        TrajectoryEfficiencyEvaluator.key: TrajectoryEfficiencyEvaluator,
    }

    @classmethod
    def metric_names(cls) -> list[str]:
        """Return the metrics that have a registered evaluator.

        Returns:
            Metric names in registration order.
        """
        return list(cls._REGISTRY)

    @classmethod
    def required_reference(cls, name: str) -> tuple[str, ...]:
        """Return the reference fields a case listing this metric must fill.

        Args:
            name: Metric name.

        Returns:
            Field names of the case ``Reference``.

        Raises:
            EvalSetupError: If no evaluator is registered for ``name``.
        """
        return cls._lookup(name).required_reference

    @classmethod
    def _lookup(cls, name: str) -> type[Evaluator]:
        """Return the evaluator class of a metric.

        Args:
            name: Metric name.

        Returns:
            The evaluator class.

        Raises:
            EvalSetupError: If no evaluator is registered for ``name``.
        """
        evaluator_cls = cls._REGISTRY.get(name)
        if evaluator_cls is None:
            valid = ", ".join(cls._REGISTRY)
            raise EvalSetupError(f"Unknown metric {name!r}. Valid: {valid}")
        return evaluator_cls

    @classmethod
    def build(cls, metrics: Sequence[str], repo: OrderRepository) -> list[Evaluator]:
        """Build the evaluator of each given metric.

        One judge model is built and shared, and only when a selected metric is an LLM
        judge, so code-only runs need no judge configuration or API key. The agent's
        contract is built only when a trajectory judge is selected.

        Args:
            metrics: Metric names, in the order the evaluators should run.
            repo: Repository on the database under test: its TODAY goes to the LLM judges,
                and its tools into the trajectory judges' contract.

        Returns:
            One evaluator per metric.

        Raises:
            EvalSetupError: If a metric is unknown.
            LLMConfigError: If a judge metric is selected but the judge isn't configured.
        """
        classes = [cls._lookup(name) for name in metrics]
        needs_judge = any(issubclass(c, LLMJudgeEvaluator) for c in classes)
        needs_contract = any(issubclass(c, TrajectoryJudgeEvaluator) for c in classes)
        judge = build_judge() if needs_judge else None
        contract = agent_contract(repo) if needs_contract else None
        reference_now = repo.reference_now()
        evaluators: list[Evaluator] = []
        for evaluator_cls in classes:
            if issubclass(evaluator_cls, TrajectoryJudgeEvaluator) and judge and contract:
                evaluators.append(evaluator_cls(judge, reference_now, contract))
            elif issubclass(evaluator_cls, LLMJudgeEvaluator) and judge:
                evaluators.append(evaluator_cls(judge, reference_now))
            else:
                evaluators.append(evaluator_cls())
        return evaluators

    @classmethod
    def prompt_versions(cls, metrics: Sequence[str]) -> dict[str, str]:
        """Return the judge prompt version of each selected judge metric.

        Args:
            metrics: Metric names.

        Returns:
            ``{metric: prompt_version}`` for the LLM-judge metrics among ``metrics``.

        Raises:
            EvalSetupError: If a metric is unknown.
        """
        versions: dict[str, str] = {}
        for name in metrics:
            evaluator_cls = cls._lookup(name)
            if issubclass(evaluator_cls, LLMJudgeEvaluator):
                versions[name] = evaluator_cls.prompt_version
        return versions

    @classmethod
    def questions(cls, metrics: Sequence[str]) -> dict[str, str]:
        """Return the question of each selected judge metric, as annotators are shown it.

        Args:
            metrics: Metric names.

        Returns:
            ``{metric: question}`` for the LLM-judge metrics among ``metrics``.

        Raises:
            EvalSetupError: If a metric is unknown.
        """
        questions: dict[str, str] = {}
        for name in metrics:
            evaluator_cls = cls._lookup(name)
            if issubclass(evaluator_cls, LLMJudgeEvaluator):
                questions[name] = evaluator_cls.question
        return questions


__all__ = ["EvaluatorFactory"]
