import core_engine_rs as core_engine
import numpy as np
from loguru import logger

from contracts.data_models import SimulationConfig, StepResult, Universe
from contracts.service_interfaces import ISimulationService


class LocalPythonSimulationService(ISimulationService):
    """
    Реализация сервиса симуляции на базе Rust extension.
    Использует core_engine_rs для максимальной производительности.
    """

    def __init__(self) -> None:
        self.engine = None
        self.buffer_a = None
        self.buffer_b = None
        self.current_buffer = None
        self.prev_buffer = None
        self.grid_size = None
        self.iteration = 0
        self.step_backend = "single"
        self.cpu_threads = None
        self.gpu_chunk_height = 128
        self.gpu_verbose = False

    def set_execution_options(
        self,
        backend: str = "single",
        cpu_threads: int | None = None,
        gpu_chunk_height: int | None = 128,
        gpu_verbose: bool = False,
    ) -> None:
        allowed = {"single", "multi", "gpu"}
        backend_value = backend.lower().strip()
        if backend_value not in allowed:
            raise ValueError(f"Unsupported backend '{backend}'. Allowed: {sorted(allowed)}")
        self.step_backend = backend_value
        self.cpu_threads = int(cpu_threads) if cpu_threads is not None else None
        self.gpu_chunk_height = int(gpu_chunk_height) if gpu_chunk_height is not None else None
        self.gpu_verbose = bool(gpu_verbose)
        logger.info(
            "Simulation backend set: backend={} cpu_threads={} gpu_chunk_height={} gpu_verbose={}",
            self.step_backend,
            self.cpu_threads,
            self.gpu_chunk_height,
            self.gpu_verbose,
        )

    @staticmethod
    def _csr_to_list(offsets: np.ndarray, neighbors: np.ndarray) -> list[list[int]]:
        """Преобразует CSR (offsets + neighbors) в список списков."""
        offsets_list = offsets.tolist()
        neighbors_list = neighbors.tolist()
        web: list[list[int]] = []
        for i in range(len(offsets_list) - 1):
            start = offsets_list[i]
            end = offsets_list[i + 1]
            web.append(neighbors_list[start:end])
        return web

    def setup_simulation(self, config: SimulationConfig) -> Universe:
        """
        Инициализирует Rust-движок и буферы.
        """
        generated = core_engine.py_generate_universe(
            master_key=config.key,
            size=config.grid_size,
            local_k=config.local_k,
            nonlocal_k=config.nonlocal_k,
            nonlocal_prob=config.nonlocal_prob,
            reciprocity_f=config.reciprocity_f,
            is_clear=False,
        )

        generated_count = len(generated)
        if generated_count == 5:
            state_1d, web_offsets, web_neighbors, nl_offsets, nl_neighbors = generated
            web = self._csr_to_list(web_offsets, web_neighbors)
            non_local_web = self._csr_to_list(nl_offsets, nl_neighbors)
        elif generated_count == 3:
            state_1d, web, non_local_web = generated
            if not isinstance(state_1d, np.ndarray):
                state_1d = np.asarray(state_1d, dtype=np.uint8)
        else:
            raise ValueError(
                f"Unsupported py_generate_universe return format: expected 3 or 5 values, got {generated_count}."
            )

        self.grid_size = config.grid_size

        # Rust возвращает 1D массив, конвертируем в 2D для Universe
        state_2d = state_1d.reshape((config.grid_size, config.grid_size))

        self.buffer_a = state_1d
        self.buffer_b = np.zeros_like(self.buffer_a)
        self.current_buffer = self.buffer_a
        self.prev_buffer = None
        self.iteration = 0

        if generated_count == 5 and hasattr(core_engine.RustSimulationEngine, "from_csr"):
            self.engine = core_engine.RustSimulationEngine.from_csr(web_offsets, web_neighbors, config.grid_size)
        else:
            self.engine = core_engine.RustSimulationEngine(web)

        return Universe(initial_state=state_2d, web_topology=web, non_local_web=non_local_web)

    def setup_from_universe(self, universe: Universe) -> None:
        """
        Инициализирует Rust-движок и буферы из уже загруженного `Universe`.
        """
        self.grid_size = int(universe.initial_state.shape[0])

        state_1d = universe.initial_state.flatten()
        self.buffer_a = state_1d
        self.buffer_b = np.zeros_like(self.buffer_a)
        self.current_buffer = self.buffer_a
        self.prev_buffer = None
        self.iteration = 0

        self.engine = core_engine.RustSimulationEngine(universe.web_topology)

    def run_step(self, rules: dict) -> StepResult:
        """
        Выполняет шаг симуляции используя RustSimulationEngine.
        """
        if self.engine is None:
            raise ValueError("Simulation not set up. Call setup_simulation first.")

        # Определяем read/write (хотя Rust engine возвращает новый массив,
        # мы можем использовать это для обновления ссылок, но RustSimulationEngine.step
        # возвращает новый numpy массив каждый раз)

        # В текущей реализации RustSimulationEngine.step возвращает НОВЫЙ массив.
        # Чтобы избежать аллокаций, в будущем можно оптимизировать Rust метод,
        # чтобы он принимал out_buffer. Но пока используем как есть.

        read_buffer = self.current_buffer

        # Выполняем шаг через Rust
        # step(self, py, read_buffer, survive_rules, birth_nums) -> PyResult<Bound<'py, PyArray1<u8>>>
        # ВАЖНО: Rust ожидает numpy arrays, поэтому конвертируем tuple -> np.array
        survive_rules = np.array(rules["survive"], dtype=np.uint8)
        birth_nums = np.array(rules["birth"], dtype=np.uint8)

        if self.step_backend == "single":
            new_state = self.engine.step(read_buffer, survive_rules, birth_nums)
        elif self.step_backend == "multi":
            if hasattr(self.engine, "step_cpu"):
                new_state = self.engine.step_cpu(read_buffer, survive_rules, birth_nums, self.cpu_threads)
            else:
                new_state = self.engine.step(read_buffer, survive_rules, birth_nums)
        elif self.step_backend == "gpu":
            if hasattr(self.engine, "step_gpu"):
                new_state = self.engine.step_gpu(
                    read_buffer,
                    survive_rules,
                    birth_nums,
                    self.gpu_chunk_height,
                    self.gpu_verbose,
                )
            else:
                raise RuntimeError("GPU backend is not available in this core_engine_rs build.")
        else:
            raise RuntimeError(f"Unsupported step backend: {self.step_backend}")

        # Обновляем
        self.prev_buffer = read_buffer
        self.current_buffer = new_state
        self.iteration += 1

        return StepResult(next_state=new_state, prev_state=read_buffer, iteration=self.iteration)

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
