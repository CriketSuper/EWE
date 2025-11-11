from dataclasses import dataclass, field
import numpy as np
from typing import Any

@dataclass
class SimulationConfig:
    """Хранит все статические настройки для одного запуска эксперимента."""
    key: str = "DefaultKey"
    grid_size: int = 128
    local_k: int = 8
    nonlocal_k: int = 0
    nonlocal_prob: float = 0
    reciprocity_f: float = 1
    rules: dict = field(default_factory=lambda: {"birth": (3,), "survive": (2, 3)})
    
    # Параметры анализа
    mi_history_depth: int = 1024
    mi_num_probes: int = 20
    mi_max_pages: int = 5  
    stability_increment: int = 5
    stability_decay: int = 1
    stability_threshold: int = 3
      
@dataclass
class Universe:
    """Результат работы generate_universe."""
    initial_state: np.ndarray
    web_topology: list[list[int]]
    non_local_web: list[list[int]]

@dataclass
class StepResult:
    """Результат работы run_step."""
    next_state: np.ndarray
    
RenderPayload = dict[str, Any]