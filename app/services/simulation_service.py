import numpy as np
from numba.typed import List

from contracts.data_models import SimulationConfig, StepResult, Universe
from contracts.service_interfaces import ISimulationService
from core_engine.src.simulation_step import simulation_step
from core_engine.src.universe_gen import generate_universe


class LocalPythonSimulationService(ISimulationService):
    """
    Временная Python-реализация сервиса симуляции.
    Использует существующие функции напрямую.
    Теперь сервис stateful: держит буферы и iteration внутри.
    """

    def __init__(self) -> None:
        self.web_typed = None
        self.buffer_a = None
        self.buffer_b = None
        self.current_buffer = None
        self.prev_buffer = None  # Для возврата prev в run_step
        self.grid_size = None
        self.iteration = 0

    def setup_simulation(self, config: SimulationConfig) -> Universe:
        """
        Новый метод: Инициализирует внутреннее состояние по конфигу.
        Возвращает Universe для оркестратора (web_topology и т.д.).
        """
        state_2d, web, non_local_web = generate_universe(
            master_key=config.key,
            size=config.grid_size,
            local_k=config.local_k,
            nonlocal_k=config.nonlocal_k,
            nonlocal_prob=config.nonlocal_prob,
            reciprocity_f=config.reciprocity_f,
            is_clear=False,
        )

        self.grid_size = config.grid_size
        self.buffer_a = state_2d.flatten()
        self.buffer_b = np.zeros_like(self.buffer_a)
        self.current_buffer = self.buffer_a
        self.prev_buffer = None  # На старте нет prev
        self.iteration = 0

        self.web_typed = List()
        for sublist in web:
            self.web_typed.append(List(sublist))

        return Universe(initial_state=state_2d, web_topology=web, non_local_web=non_local_web)

    def run_step(self, rules: dict) -> StepResult:
        """
        Выполняет шаг симуляции in-place.
        Возвращает (prev_state_1d, current_state_1d) для анализа.
        Если первый шаг, prev_state_1d = None.
        """
        if self.current_buffer is None:
            raise ValueError("Simulation not set up. Call setup_simulation first.")

        # Определяем read/write
        if self.iteration % 2 == 0:
            read_buffer = self.buffer_a
            write_buffer = self.buffer_b
        else:
            read_buffer = self.buffer_b
            write_buffer = self.buffer_a

        # Выполняем шаг
        simulation_step(
            out_state_1d=write_buffer,
            current_state_1d=read_buffer,
            web=self.web_typed,
            SURVIVE_RULES=rules["survive"],
            BIRTH_NUMS=rules["birth"],
        )

        # Обновляем
        self.prev_buffer = read_buffer
        self.current_buffer = write_buffer
        self.iteration += 1

        return StepResult(next_state=write_buffer, prev_state=read_buffer, iteration=self.iteration)

    def get_current_state_1d(self) -> np.ndarray:
        """Getter для текущего состояния в 1D."""
        if self.current_buffer is None:
            raise ValueError("No current state available.")
        return self.current_buffer

    def get_current_state_view(self) -> np.ndarray:
        """Getter для 2D представления состояния."""
        if self.grid_size is None:
            raise ValueError("Grid size not set.")
        return self.current_buffer.reshape((self.grid_size, self.grid_size))

    def flip_cell(self, x: int, y: int) -> None:
        """
        Переключает состояние клетки по координатам (x, y).
        Безопасно модифицирует текущий буфер.
        """
        if self.grid_size is None or self.current_buffer is None:
            raise ValueError("Simulation not initialized.")

        # Индекс в 1D массиве: y * width + x
        idx = y * self.grid_size + x
        if 0 <= idx < self.current_buffer.size:
            self.current_buffer[idx] = 1 - self.current_buffer[idx]
        else:
            raise IndexError(f"Cell coordinates ({x}, {y}) out of bounds.")
