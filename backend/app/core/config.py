from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from shared.feature_spec import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", populate_by_name=True)

    require_admin_token: bool = False
    admin_token: SecretStr | None = None
    database_url: SecretStr | None = None
    redis_timeout_ms: int = Field(default=15, gt=0, le=10000)
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    model_artifacts_dir: Path = Field(default=ROOT / "ml/artifacts", validation_alias="MODEL_ARTIFACTS_DIR")

    def validate_release(self) -> None:
        if not self.require_admin_token:
            return
        token = self.admin_token.get_secret_value() if self.admin_token else ""
        if (
            len(token) < 16
            or not token.isascii()
            or not token.isprintable()
            or any(c.isspace() for c in token)
            or len(set(token)) == 1
            or token.lower().startswith(("changeme", "change-me", "replace-me", "your-token"))
        ):
            raise RuntimeError("FRAUD_ADMIN_TOKEN must be a non-placeholder token of at least 16 printable characters")
