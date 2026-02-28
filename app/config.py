import sys
from pathlib import Path
from typing import Literal, Tuple

from loguru import logger
from pydantic import ConfigDict, PositiveInt, field_validator
from pydantic.dataclasses import dataclass

BASE_DIR = Path(__file__).parent.parent


@dataclass(config=ConfigDict(frozen=True))  # frozen для иммутабельности
class AppInfoConfig:
    """Meta-Information of app"""

    APP_NAME: str = "Emergent Worlds Engine"
    APP_VERSION: str = "0.1.0-alpha"
    AUTHOR: str = "Ciriketo/EWE Team"
    CONTACT_EMAIL: str = "email@email.com"  # TODO: make new email for project


@dataclass(config=ConfigDict(frozen=True))
class PathsConfig:
    """Managment for paths in app"""

    BASE_DIR: Path = BASE_DIR
    EXPERIMENTS_DIR: Path = BASE_DIR / "experiments"
    PRESETS_DIR: Path = BASE_DIR / "presets"
    RESULTS_DIR: Path = BASE_DIR / "results"
    LOG_DIR: Path = BASE_DIR / "logs"
    CACHE_DIR: Path = BASE_DIR / "cache"  # For universes cache, mi cache etc.

    @field_validator("BASE_DIR", "EXPERIMENTS_DIR", mode="after")  # Пример для путей
    @classmethod
    def validate_path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Path does not exist: {v}")
        return v


@dataclass(config=ConfigDict(frozen=True))
class LoggingConfig:
    """Settings for Loguru logging"""

    CONSOLE_LOG_LEVEL: Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    FILE_LOG_LEVEL: Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"] = "DEBUG"

    LOG_FILE: Path = PathsConfig.LOG_DIR / "app.log"  # Зависит от PathsConfig, но статично

    LOG_FORMAT: str = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )


@dataclass(config=ConfigDict(frozen=True))
class GuiConfig:
    """GUI Config"""

    DEFAULT_WINDOW_SIZE: Tuple[int, int] = (1920, 1080)
    TIMER_INTERVAL_MS: PositiveInt = 33  # PositiveInt из pydantic — >0
    BASE_THEME: str = "dark_theme"


@dataclass(config=ConfigDict(frozen=True))
class DeveloperConfig:
    """Settings for Developers"""

    DEBUG_MODE: bool = True


# Main Class (без изменений, но теперь с Pydantic-валидацией подклассов)
@dataclass(config=ConfigDict(frozen=True))
class AppSettings:
    info: AppInfoConfig = AppInfoConfig()
    paths: PathsConfig = PathsConfig()
    logging: LoggingConfig = LoggingConfig()
    gui: GuiConfig = GuiConfig()
    dev: DeveloperConfig = DeveloperConfig()


settings = AppSettings()

# Функции setup_logging и т.д. остаются без изменений — они используют settings как есть.


def setup_logging() -> None:
    """Call this function at the start of the app. Configures Loguru."""
    settings.paths.LOG_DIR.mkdir(exist_ok=True)

    logger.remove()

    logger.add(sys.stderr, level=settings.logging.CONSOLE_LOG_LEVEL, format=settings.logging.LOG_FORMAT, colorize=True)

    logger.add(
        settings.logging.LOG_FILE,
        level=settings.logging.FILE_LOG_LEVEL,
        format=settings.logging.LOG_FORMAT,
        rotation="10 MB",  # New file every 10 MB
        compression="zip",  # Zip olg logs zip
        enqueue=True,  # Make logging safe for multiprocessing
        backtrace=True,  # Show full stacktrace at errors
        diagnose=True,  # Add variables to backtrace
    )

    logger.info(f"Logging configured for {settings.info.APP_NAME} v{settings.info.APP_VERSION}")


def setup_logging_for_gui(gui_sink: any) -> None:  # gui_sink: QPlainTextEditSink
    """GUI handler for logger"""
    logger.add(gui_sink, level="INFO", format="<level>{level: <8}</level> | <level>{message}</level>", colorize=False)


settings = AppSettings()
