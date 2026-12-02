from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

env_file = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(env_file, override=False)


class Settings(BaseSettings):
    app_name: str = "EvalSuite"
    app_version: str = "0.1.0"
    debug: bool = False
    database_url: str = "sqlite:///./evalsuite.db"
    llm_request_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_min_request_interval_seconds: float = Field(default=1.0, ge=0, le=60)
    llm_rate_limit_max_retries: int = Field(default=3, ge=0, le=5)
    llm_rate_limit_base_delay_seconds: float = Field(default=1.0, gt=0, le=60)
    llm_rate_limit_max_delay_seconds: float = Field(default=30.0, gt=0, le=300)
    evaluation_judge_model: str | None = None
    model_credential_encryption_key: SecretStr | None = None

    model_config = SettingsConfigDict(
        env_file=env_file,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
