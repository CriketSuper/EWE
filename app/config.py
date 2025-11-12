import logging
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

@dataclass(frozen=True)
class AppInfoConfig:
    """Meta-Information of app"""
    APP_NAME: str = "Emergent Worlds Engine"
    APP_VERSION: str = "0.1.0-alpha"
    AUTHOR: str = "Ciriketo/EWE Team"
    CONTACT_EMAIL: str = "email@email.com"  # TODO: make new email for project

@dataclass(frozen=True)
class PathsConfig:
    """Managment for paths in app"""
    BASE_DIR: Path = BASE_DIR
    EXPERIMENTS_DIR: Path = BASE_DIR / "experiments"
    RESULTS_DIR: Path = BASE_DIR / "results"
    LOG_DIR: Path = BASE_DIR / "logs"
    CACHE_DIR: Path = BASE_DIR / "cache" # For universes cache, mi cache etc.
    
@dataclass(frozen=True)
class LoggingConfig:
    """Settings for logging"""
    LOG_LEVEL: int = logging.INFO # Levels: DEBUG, INFO, WARNING, ERROR
    LOG_FILE: Path = PathsConfig.LOG_DIR / "app.log"
    # Log Format: [Time] - Level - Module_Name - Message
    LOG_FORMAT: str = "[%(asctime)s] - %(levelname)s - %(name)s - %(message)s"

@dataclass(frozen=True)
class GuiConfig:
    """GUI Config"""
    DEFAULT_WINDOW_SIZE: tuple[int, int] = (1800, 1000)
    # Simulation Interval
    # 33 ms ≈ 30 fps
    TIMER_INTERVAL_MS: int = 33
    
@dataclass(frozen=True)
class DeveloperConfig:
    """Settings for Developers"""
    DEBUG_MODE: bool = True
    
# Main Class
@dataclass(frozen=True)
class AppSettings:
    info: AppInfoConfig = AppInfoConfig()
    paths: PathsConfig = PathsConfig()
    logging: LoggingConfig = LoggingConfig()
    gui: GuiConfig = GuiConfig()
    dev: DeveloperConfig = DeveloperConfig()


settings = AppSettings()

def setup_logging():
    """Call this function in start of the app."""
    settings.paths.LOG_DIR.mkdir(exist_ok=True)

    logging.basicConfig(
        level=settings.logging.LOG_LEVEL,
        format=settings.logging.LOG_FORMAT,
        handlers=[
            logging.FileHandler(settings.logging.LOG_FILE),
            logging.StreamHandler() # Console output
        ]
    )
    logging.info(f"Logging configured for {settings.info.APP_NAME} v{settings.info.APP_VERSION}")