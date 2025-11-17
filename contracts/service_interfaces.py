from abc import ABC, abstractmethod

import numpy as np

from .data_models import RenderPayload, SimulationConfig, Universe


class ISimulationService(ABC):
    """Интерфейс для сервиса, отвечающего за 'физику' мира."""

    @abstractmethod
    def setup_simulation(self, config: SimulationConfig) -> Universe:
        """Инициализирует симуляцию по конфигурации и возвращает топологию (universe)."""
        pass

    @abstractmethod
    def run_step(self, rules: dict) -> tuple[np.ndarray, np.ndarray]:
        """Выполняет один шаг симуляции и возвращает (prev_state_1d, current_state_1d)."""
        pass

    @abstractmethod
    def get_current_state_1d(self) -> np.ndarray:
        """Возвращает текущее состояние в 1D формате."""
        pass

    @abstractmethod
    def get_current_state_view(self) -> np.ndarray:
        """Возвращает 2D представление текущего состояния."""
        pass


class IAnalysisService(ABC):
    """Интерфейс для сервиса, отвечающего за извлечение смысла из данных."""

    @abstractmethod
    def reset_for_new_run(self, history_depth: int, grid_size: int, stability_params: dict) -> None:
        """Сбрасывает состояние анализатора для нового запуска."""
        pass

    @abstractmethod
    def calculate_metrics(self, current_state_1d: np.ndarray, prev_state_1d: np.ndarray, iteration: int) -> dict:
        """Рассчитывает метрики для текущего шага."""
        pass

    @abstractmethod
    def update_stability_map(
        self, current_map: np.ndarray, current_state: np.ndarray, prev_state: np.ndarray
    ) -> np.ndarray:
        """Обновляет карту стабильности."""
        pass

    @abstractmethod
    def update_history(self, state_1d: np.ndarray) -> None:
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

    @abstractmethod
    def run_mi_analysis_for_page(
        self, stability_map: np.ndarray, page_num: int, probes_per_page: int, max_pages: int
    ) -> dict:
        """
        Выбирает наиболее активные зонды для указанной страницы и выполняет для них MI-анализ.
        """
        pass

    @abstractmethod
    def get_structural_links_for_probes(self, probe_indices: list[int], web_topology: list) -> dict:
        """Строит карту физических (структурных) связей для заданных зондов."""
        pass


# Можно сразу добавить и третий интерфейс для полноты картины
class IProjectService(ABC):
    """Интерфейс для сервиса, отвечающего за работу с файлами и конфигурациями."""

    @abstractmethod
    def load_config(self, filepath: str) -> SimulationConfig:
        """Загружает конфигурацию эксперимента из файла."""
        pass
