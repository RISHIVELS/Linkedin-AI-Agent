from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _resolve_command(command_name: str) -> str:
    command = shutil.which(command_name)
    if command:
        return command

    local_command = Path(sys.executable).resolve().parent / command_name
    if local_command.exists():
        return str(local_command)

    return command_name


@dataclass(frozen=True)
class Settings:
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    image_provider: str = os.getenv("HF_IMAGE_PROVIDER", "nscale")
    image_model: str = os.getenv(
        "HF_IMAGE_MODEL",
        "black-forest-labs/FLUX.1-schnell",
    )
    serper_command: str = _resolve_command("serper-mcp-server")
    scrapling_command: str = _resolve_command("scrapling")


def configure_observability() -> None:
    for key in (
        "LANGSMITH_TRACING",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
    ):
        value = os.getenv(key)
        if value:
            os.environ[key] = value


def required_env_vars() -> list[str]:
    return [
        "OPENAI_API_KEY",
        "SERPER_API_KEY",
        "HF_TOKEN",
    ]


def missing_env_vars() -> list[str]:
    return [key for key in required_env_vars() if not os.getenv(key)]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    configure_observability()
    return Settings()
