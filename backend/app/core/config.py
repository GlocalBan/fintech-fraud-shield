from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from shared.decision_policy import SPEC
from shared.feature_spec import ROOT


def validate_pool_budget(uvicorn_workers: int, db_pool_size: int, db_max_overflow: int) -> int:
    capacity = uvicorn_workers * (db_pool_size + db_max_overflow)
    if (
        not all(type(x) is int for x in (uvicorn_workers, db_pool_size, db_max_overflow))
        or uvicorn_workers < 1
        or db_pool_size < 1
        or db_max_overflow < 0
        or capacity > 80
    ):
        raise ValueError("Reserve PostgreSQL connections for workers and operators")
    return capacity


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", populate_by_name=True)

    require_admin_token: bool = True
    admin_token: SecretStr | None = None
    exploration_rate: float = Field(default=0.0, ge=0.0, le=0.05, allow_inf_nan=False)
    exploration_max_amount: float = Field(default=150.0, ge=0.0, le=150.0, allow_inf_nan=False)
    exploration_salt: SecretStr = SecretStr("")
    exploration_policy_version: str = Field(default="exp-v1-block-to-review", min_length=1, max_length=32)
    chronon_snapshot_enabled: bool = True
    admission_min: int = Field(default=16, gt=0)
    admission_initial: int = Field(default=32, gt=0)
    admission_max: int = Field(default=64, gt=0)
    database_url: SecretStr | None = None
    uvicorn_workers: int = Field(default=3, gt=0)
    db_pool_size: int = Field(default=12, gt=0)
    db_max_overflow: int = Field(default=12, ge=0)
    queue_controller_enabled: bool = True
    queue_target_review_rate: float = Field(default=SPEC["guardrails"]["max_review_rate_holdout"], ge=0, le=1)
    queue_lambda_step: float = Field(default=0.25, gt=0, allow_inf_nan=False)
    queue_lambda_max: float = Field(default=15.0, ge=0, allow_inf_nan=False)
    redis_max_connections: int = Field(default=64, ge=64)
    redis_connect_timeout_ms: int = Field(default=25, gt=0, le=10000)
    redis_op_timeout_ms: int = Field(default=50, gt=0, le=10000)
    failure_threshold: int = Field(default=5, gt=0)
    recovery_timeout_sec: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    model_artifacts_dir: Path = Field(default=ROOT / "ml/artifacts/v22/runtime", validation_alias="MODEL_ARTIFACTS_DIR")

    @model_validator(mode="after")
    def pool_budget(self):
        validate_pool_budget(self.uvicorn_workers, self.db_pool_size, self.db_max_overflow)
        return self

    def validate_release(self) -> None:
        validate_pool_budget(self.uvicorn_workers, self.db_pool_size, self.db_max_overflow)
        if self.exploration_rate > 0:
            salt = self.exploration_salt.get_secret_value()
            normalized = salt.lower().replace("_", "").replace("-", "")
            if (
                len(salt) < 16
                or not salt.isprintable()
                or any(c.isspace() for c in salt)
                or len(set(salt)) == 1
                or any(
                    word in normalized
                    for word in ("placeholder", "changeme", "replaceme", "yoursalt", "example", "default", "yourtoken")
                )
            ):
                raise RuntimeError("FRAUD_EXPLORATION_SALT must be a non-placeholder secret of at least 16 characters")
        if not self.require_admin_token:
            return
        token = self.admin_token.get_secret_value() if self.admin_token else ""
        if (
            len(token) < 16
            or not token.isascii()
            or not token.isprintable()
            or any(c.isspace() for c in token)
            or len(set(token)) == 1
            or any(
                part in token.lower().replace("_", "-")
                for part in ("changeme", "change-me", "replace-me", "your-token", "placeholder")
            )
        ):
            raise RuntimeError("FRAUD_ADMIN_TOKEN must be a non-placeholder token of at least 16 printable characters")
