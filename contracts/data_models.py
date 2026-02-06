from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class MetricsConfig(BaseModel):
    """Настройки для AnalyticsEngine."""

    active_metrics: List[str] = Field(
        default_factory=lambda: ["density", "delta", "compression", "shannon_entropy", "fractal_dimension"]
    )


class MIConfig(BaseModel):
    """Настройки для MutualInformationAnalyzer."""

    history_depth: int = Field(default=128, ge=1)
    num_probes: int = Field(default=20, ge=1)
    max_pages: int = Field(default=5, ge=1)
    max_lag: int = Field(default=50, ge=1)
    top_n: int = Field(default=5, ge=1)


class StabilityConfig(BaseModel):
    """Настройки для карты стабильности."""

    increment: int = Field(default=5, ge=1)
    decay: int = Field(default=1, ge=0)
    threshold: int = Field(default=3, ge=0)


class RuntimeConfig(BaseModel):
    """Настройки выполнения симуляции."""

    max_iterations: int = Field(default=100000, ge=1)
    max_history_size: int = Field(default=100000, ge=1)
    metrics_interval: int = Field(default=100, ge=1)


class AnalysisConfig(BaseModel):
    """Общая конфигурация всех аналитических инструментов."""

    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    mi: MIConfig = Field(default_factory=MIConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)


class SimulationConfig(BaseModel):
    """
    Хранит параметры мира.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    key: str = "DefaultKey"
    grid_size: int = Field(default=128, ge=1)
    local_k: int = Field(default=8, ge=0)
    nonlocal_k: int = Field(default=0, ge=0)
    nonlocal_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    reciprocity_f: float = Field(default=1.0, ge=0.0, le=1.0)

    rules: Dict[str, Tuple[int, ...]] = Field(default_factory=lambda: {"birth": (3,), "survive": (2, 3)})

    # Включаем AnalysisConfig как вложенное поле.
    # Это позволит в YAML писать:
    # analysis:
    #   mi:
    #     history_depth: 2048
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    # Включаем RuntimeConfig как вложенное поле.
    # Это позволит в YAML писать:
    # runtime:
    #   max_iterations: 100000
    #   max_history_size: 100000
    #   metrics_interval: 100
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @field_validator("rules")
    @classmethod
    def validate_rules_keys(cls, v: dict) -> dict:
        if not all(k in {"birth", "survive"} for k in v):
            raise ValueError("rules must contain only 'birth' and 'survive' keys")
        return v


class Universe(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    initial_state: np.ndarray
    web_topology: List[List[int]]
    non_local_web: List[List[int]]

    @field_validator("initial_state")
    @classmethod
    def validate_array_2d(cls, v: np.ndarray) -> np.ndarray:
        if v.ndim != 2:
            raise ValueError("Array must be 2D")
        return v


# Превращаем RenderPayload в строгий контракт!
class RenderPayload(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    state: np.ndarray  # 2D view
    metrics: Dict[str, float]
    stability_map: np.ndarray
    iteration: int
    is_paused: bool
    view_mode: str

    # Опциональные поля (могут быть None)
    mi_links: Optional[Dict[int, List[dict]]] = None
    structural_links: Optional[Dict[int, List[dict]]] = None
    show_web_overlay: bool = False
    non_local_web_links: Optional[Dict[int, List[dict]]] = None

    def __iter__(self) -> Iterator[Tuple[str, Any]]:
        # Allow dict(RenderPayload(...)) to produce a plain dict.
        return iter(self.model_dump().items())

    def __getitem__(self, key: str) -> object:
        return self.model_dump()[key]


class StepResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    next_state: np.ndarray
    prev_state: np.ndarray
    iteration: int
