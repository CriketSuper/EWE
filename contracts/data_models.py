import dataclasses
from typing import Any, List

import numpy as np
from pydantic import ConfigDict, field_validator
from pydantic.dataclasses import dataclass


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))  # Для numpy types
class SimulationConfig:
    """Хранит все статические настройки для одного запуска эксперимента."""

    key: str = "DefaultKey"
    grid_size: int = 128
    local_k: int = 8
    nonlocal_k: int = 0
    nonlocal_prob: float = 0
    reciprocity_f: float = 1
    rules: dict = dataclasses.field(default_factory=lambda: {"birth": (3,), "survive": (2, 3)})

    # Параметры анализа
    mi_history_depth: int = 1024
    mi_num_probes: int = 20
    mi_max_pages: int = 5
    stability_increment: int = 5
    stability_decay: int = 1
    stability_threshold: int = 3

    # Пример custom validator (mode='before' для coercion/pre-check)
    @field_validator("grid_size", "local_k", "nonlocal_k", mode="before")
    @classmethod
    def validate_positive_int(cls, v: np.ndarray) -> int:
        if not isinstance(v, (int, str)) or (isinstance(v, str) and not v.isdigit()):
            raise ValueError("Must be a positive integer")
        val = int(v)
        if val < 0:
            raise ValueError("Must be non-negative")
        return val

    # Validator для rules (проверить структуру)
    @field_validator("rules", mode="before")
    @classmethod
    def validate_rules(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, dict) or not all(k in {"birth", "survive"} for k in v):
            raise ValueError("rules must be dict with 'birth' and 'survive' keys")
        for key in v:
            if not isinstance(v[key], (list, tuple)) or not all(isinstance(i, int) for i in v[key]):
                raise ValueError(f"{key} must be list/tuple of integers")
        return v


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))  # Для np.ndarray
class Universe:
    """Результат работы generate_universe."""

    initial_state: np.ndarray
    web_topology: List[List[int]]
    non_local_web: List[List[int]]

    # Validator для np.ndarray (пример: проверить, что это 2D array)
    @field_validator("initial_state")
    @classmethod
    def validate_initial_state(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray) or v.ndim != 2:
            raise ValueError("initial_state must be a 2D numpy array")
        return v


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class StepResult:
    """Результат работы run_step."""

    next_state: np.ndarray

    # Аналогичный validator
    @field_validator("next_state")
    @classmethod
    def validate_next_state(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray) or v.ndim != 2:
            raise ValueError("next_state must be a 2D numpy array")
        return v


RenderPayload = dict[str, Any]
