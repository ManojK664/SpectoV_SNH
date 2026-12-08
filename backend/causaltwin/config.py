"""Application settings and default domain constants for CausalTwin."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or defaults."""

    app_name: str = "CausalTwin API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    default_seed: int = 42
    default_sample_count: int = 400
    max_causal_lag: int = 3
    significance_alpha: float = 0.05
    target_failure_threshold: float = 0.15
    bootstrap_samples: int = 40

    model_config = SettingsConfigDict(env_prefix="CAUSALTWIN_", extra="ignore")


settings = Settings()
