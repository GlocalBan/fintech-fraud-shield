from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from shared.feature_spec import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", populate_by_name=True)

    admin_token: SecretStr | None = None
    database_url: SecretStr | None = None
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    model_artifacts_dir: Path = Field(default=ROOT / "ml/artifacts", validation_alias="MODEL_ARTIFACTS_DIR")
