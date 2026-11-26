# app/core/config.py
from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Student Early Warning System"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field("development", env="ENVIRONMENT")

    # Swapped from PostgreSQL to a local SQLite file
    DATABASE_URL: str = Field(
        "sqlite:///./student_ai.db", 
        env="DATABASE_URL"
    )
    
    RISK_THRESHOLD: float = 0.70
    MONITOR_THRESHOLD: float = 0.30

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()