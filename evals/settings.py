"""Eval-only settings.

Loaded from ``EVAL_*`` environment variables and the project's ``.env``. API keys, policy
values and ``DB_PATH`` are *not* here: evals read them from :mod:`orderpilot.settings`, so
graders and tools always share one policy.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from orderpilot.settings import PROJECT_ROOT, ProviderName


class EvalSettings(BaseSettings):
    """Eval-only configuration, loaded from ``EVAL_*`` environment variables and ``.env``.

    Attributes:
        JUDGE_PROVIDER: Provider of the LLM judge.
        JUDGE_MODEL: Judge model name. ``None`` until chosen; building the judge then fails
            with a clear error.
        JUDGE_TEMPERATURE: Sampling temperature of the judge. ``None`` sends no temperature.
        REPEATS: Runs per example (k), used for pass^k and pass@k.
        MAX_CONCURRENCY: Maximum parallel target runs in one experiment.
        READY_KAPPA: Least Cohen's kappa against the human labels for a judge to be ready
            to gate (``docs/evals.md``, section 6).
        READY_RATE_LOWER_BOUND: Least 95% Wilson lower bound of TPR and of TNR for a judge
            to be ready.
        READY_MAX_FLIP_RATE: Largest share of items whose verdicts may differ across
            repeats for a judge to be ready.
    """

    model_config = SettingsConfigDict(
        env_prefix="EVAL_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    JUDGE_PROVIDER: ProviderName = "openai"
    JUDGE_MODEL: str | None = None
    JUDGE_TEMPERATURE: float | None = None
    REPEATS: int = Field(default=3, ge=1)
    MAX_CONCURRENCY: int = Field(default=4, ge=1)
    READY_KAPPA: float = Field(default=0.8, ge=-1, le=1)
    READY_RATE_LOWER_BOUND: float = Field(default=0.7, ge=0, le=1)
    READY_MAX_FLIP_RATE: float = Field(default=0.1, ge=0, le=1)


eval_settings = EvalSettings()

__all__ = ["EvalSettings", "eval_settings"]
