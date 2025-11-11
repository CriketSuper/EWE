import numpy as np
from typing import Optional

# --- Эти импорты будут заменены на настоящие интерфейсы и модели ---
from contracts.service_interfaces import ISimulationService, IAnalysisService
from contracts.data_models import SimulationConfig, RenderPayload

class SimulationOrchestrator:
    """
    Управляет жизненным циклом ОДНОЙ сессии симуляции.
    """
    
    def __init__(self, sim_service: ISimulationService, analysis_service: IAnalysisService):
        """
        Инициализируется сервисами-исполнителями.
        """
        
        self.sim_service = sim_service
        self.analysis_service = analysis_service

        # --- Состояние текущего запущенного мира ---
        self.config: SimulationConfig = None
        self.current_state: Optional[np.ndarray] = None
        self.web_topology: Optional[list] = None
        self.non_local_web: Optional[list] = None
        self.stability_map: Optional[np.ndarray] = None
        self.iteration: int = 0
        self.is_paused: bool = True
        
        # --- Состояние управления GUI ---
        self.current_view_mode = 'stability' # 'stability', 'mi', 'structural'
        self.show_web_overlay = False
        
        # --- Состояние для MI-пейджинга ---
        self.mi_probe_page: int = 1
        self.current_mi_page_links: Optional[dict] = None
        self.structural_links_cache = {} # <--- НОВОЕ СОСТОЯНИЕ
        self.current_structural_links = None # <--- НОВОЕ СОСТОЯНИЕ
        
    def setup_simulation(self, config: SimulationConfig):
        """
        Настраивает и инициализирует новый мир для симуляции.
        """
        
        self.config = config
        
        universe = self.sim_service.generate_universe(
            key = config.key,
            size = config.grid_size,
            local_k = config.local_k,
            nonlocal_k = config.nonlocal_k,
            nonlocal_prob = config.nonlocal_prob,
            reciprocity_f = config.reciprocity_f,            
        )
        
        self.buffer_a = universe.initial_state.flatten()
        self.buffer_b = np.zeros_like(self.buffer_a)
        self.current_state_view = self.buffer_a.reshape((config.grid_size, config.grid_size))
        
        self.stability_map = np.zeros_like(self.current_state_view, dtype=np.float32)
        
        self.web_topology = universe.web_topology
        self.non_local_web = universe.non_local_web

        self.structural_links_cache.clear()
        self.iteration = 0
        self.is_paused = True # Всегда начинаем на паузе
        
        self.analysis_service.reset_for_new_run(
            history_depth=config.mi_history_depth,
            grid_size=config.grid_size,
            stability_params={
                'increment': config.stability_increment,
                'decay': config.stability_decay,
                'threshold': config.stability_threshold
            }
        )
        # TODO: change it to logger
        print(f"Orchestrator: Simulation '{config.key}' is set up and ready.")
        
    def run_single_step(self) -> RenderPayload:
        """
        Выполняет один шаг симуляции и анализа.
        Возвращает пакет данных, необходимый для отрисовки, или None, если на паузе.
        """
        
        if self.is_paused or self.buffer_a is None:
            return None

        # 1. Определяем, какой буфер для чтения, какой для записи
        if self.iteration % 2 == 0:
            read_buffer = self.buffer_a
            write_buffer = self.buffer_b
        else:
            read_buffer = self.buffer_b
            write_buffer = self.buffer_a
        
        # 2. Делегируем шаг симуляции, передавая ОБА буфера
        self.sim_service.run_step(
            out_buffer_1d=write_buffer,
            current_state_1d=read_buffer,
            rules=self.config.rules
        )

        # 3. Обновляем 2D "представление" для GUI
        self.current_state_view = write_buffer.reshape((self.config.grid_size, self.config.grid_size))

        # 4. Аналитика теперь работает с read_buffer (старое состояние) и write_buffer (новое)
        metrics = self.analysis_service.calculate_metrics(
            current_state_1d=write_buffer,
            prev_state_1d=read_buffer,
            iteration=self.iteration
        )
        
        self.analysis_service.update_history(write_buffer)
        
        self.stability_map = self.analysis_service.update_stability_map(
            current_map=self.stability_map,
            current_state=write_buffer.reshape((self.config.grid_size, self.config.grid_size)),
            prev_state=read_buffer.reshape((self.config.grid_size, self.config.grid_size))
        )
        
        self.iteration += 1
        
        # 5. Собираем все данные для отрисовки в один объект
        payload = {
            "state": self.current_state_view,
            "metrics": metrics,
            "stability_map": self.stability_map,
            "iteration": self.iteration,
            "is_paused": self.is_paused,
            "view_mode": self.current_view_mode,
            "mi_links": self.current_mi_page_links,
            "structural_links": self.current_structural_links, # <--- НОВОЕ
            "show_web_overlay": self.show_web_overlay, # <--- НОВОЕ
            "non_local_web_links": self.analysis_service.get_web_links(self.non_local_web) if self.show_web_overlay else None
        }
        
        return payload
    
    def toggle_pause(self, state: Optional[bool] = None):
        """Теперь может принимать состояние (True=пауза, False=плей)."""
        if state is not None:
            self.is_paused = state
        else:
            self.is_paused = not self.is_paused
        print(f"Orchestrator: Simulation {'PAUSED' if self.is_paused else 'RUNNING'}")

    def flip_cell(self, x: int, y: int):
        if self.current_state_view is not None:
            self.current_state_view[y, x] = 1 - self.current_state_view[y, x]
            print(f"Orchestrator: Flipped cell at ({x}, {y})")

    def set_view_mode(self, mode: str):
        self.current_view_mode = mode
        # TODO: change it to logger
        print(f"Orchestrator: View mode set to '{mode}'")
    
    def toggle_web_overlay(self):
        self.show_web_overlay = not self.show_web_overlay
        # TODO: change it to logger
        print(f"Orchestrator: Web overlay {'ON' if self.show_web_overlay else 'OFF'}")
        
    def request_mi_analysis(self):
        """
        Метод-команда для запуска MI-анализа.
        Инкапсулирует логику выбора зондов и пейджинга.
        """
        if not self.analysis_service.is_mi_ready:
            print("Orchestrator: MI analysis requested, but service is not ready.")
            return

        self.set_view_mode('mi')
        self.toggle_pause(True) # Принудительно ставим на паузу

        # --- Логика выбора зондов из старого кода ---
        flat_stability_map = self.stability_map.flatten()
        sorted_indices = np.argsort(flat_stability_map)[::-1]
        
        # Параметры пейджинга берем из конфига
        num_probes = self.config.mi_num_probes
        max_pages = self.config.mi_max_pages

        if self.mi_probe_page > max_pages:
            self.mi_probe_page = 1
        
        start_index = (self.mi_probe_page - 1) * num_probes
        end_index = start_index + num_probes
        probe_indices_for_page = sorted_indices[start_index:end_index].tolist()
        
        # Делегируем вычисление сервису
        links = self.analysis_service.run_mi_analysis_for_probes(
            stability_map=self.stability_map,
            probe_indices=probe_indices_for_page
        )
        
        # Сохраняем результат для отрисовки
        self.current_mi_page_links = links
        # TODO: change it to logger
        print(f"Orchestrator: MI Analysis complete for page {self.mi_probe_page}.")
        
        self.mi_probe_page += 1
    
    def _calculate_structural_links(self, probe_indices, web_topology):
        """Строит карту физических связей для заданных зондов."""
        links = {}
        
        for probe_idx in probe_indices:
            neighbors = web_topology[probe_idx]
            links[probe_idx] = [{'target_idx': neighbor} for neighbor in neighbors]
            
        return links
     
    def request_structural_links(self):
        self.set_view_mode('structural')
        if not self.current_mi_page_links:
            print("Orchestrator: Run MI analysis ('m') first to select probes.")
            return

        probe_indices = list(self.current_mi_page_links.keys())
        cache_key = tuple(sorted(probe_indices))
        
        if cache_key in self.structural_links_cache:
            self.current_structural_links = self.structural_links_cache[cache_key]
            return

        # Используем helper-функцию, в будущем ее можно перенести в сервис
        links = self._calculate_structural_links(probe_indices, self.web_topology)
        self.structural_links_cache[cache_key] = links
        self.current_structural_links = links