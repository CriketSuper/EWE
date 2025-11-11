from abc import ABC, abstractmethod
import numpy as np

from .data_models import Universe, StepResult, SimulationConfig, RenderPayload

class ISimulationService(ABC):
    """Интерфейс для сервиса, отвечающего за 'физику' мира."""

    @abstractmethod
    def generate_universe(self, key: str, size: int, **kwargs) -> Universe:
        """Генерирует новый мир по заданным параметрам."""
        pass

    @abstractmethod
    def run_step(self, out_buffer_1d: np.ndarray, current_state_1d: np.ndarray, rules: dict) -> None:
        """Выполняет один шаг симуляции."""
        pass

class IAnalysisService(ABC):
    """Интерфейс для сервиса, отвечающего за извлечение смысла из данных."""

    @abstractmethod
    def reset_for_new_run(self, history_depth: int, grid_size: int, stability_params: dict):
        """Сбрасывает состояние анализатора для нового запуска."""
        pass

    @abstractmethod
    def calculate_metrics(self, current_state_1d: np.ndarray, prev_state_1d: np.ndarray, iteration: int) -> dict:
        """Рассчитывает метрики для текущего шага."""
        pass

    @abstractmethod
    def update_stability_map(self, current_map: np.ndarray, current_state: np.ndarray, prev_state: np.ndarray) -> np.ndarray:
        """Обновляет карту стабильности."""
        pass
    
    @abstractmethod
    def update_history(self, state_1d: np.ndarray):
        """Добавляет состояние в буфер истории для MI-анализа."""
        pass

    @property
    @abstractmethod
    def is_mi_ready(self) -> bool:
        """Проверяет, готов ли сервис к MI-анализу (например, заполнен ли буфер истории)."""
        pass

    @abstractmethod
    def run_mi_analysis_for_probes(self, stability_map: np.ndarray, probe_indices: list[int]) -> dict:
        """Выполняет MI-анализ для заданного списка зондов."""
        pass

# Можно сразу добавить и третий интерфейс для полноты картины
class IProjectService(ABC):
    """Интерфейс для сервиса, отвечающего за работу с файлами и конфигурациями."""
    
    @abstractmethod
    def load_config(self, filepath: str) -> SimulationConfig:
        """Загружает конфигурацию эксперимента из файла."""
        pass