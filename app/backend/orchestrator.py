from typing import Optional

import numpy as np
from loguru import logger

from contracts.data_models import RenderPayload, SimulationConfig

# --- Эти импорты будут заменены на настоящие интерфейсы и модели ---
from contracts.service_interfaces import IAnalysisService, ISimulationService


class SimulationOrchestrator:
    """
    Управляет жизненным циклом ОДНОЙ сессии симуляции.
    """

    def __init__(self, sim_service: ISimulationService, analysis_service: IAnalysisService) -> None:
        """
        Инициализируется сервисами-исполнителями.
        """

        self.sim_service = sim_service
        self.analysis_service = analysis_service

        # --- Состояние текущего запущенного мира ---
        self.config: SimulationConfig = None
        self.web_topology: Optional[list] = None
        self.non_local_web: Optional[list] = None
        self.stability_map: Optional[np.ndarray] = None
        self.iteration: int = 0
        self.is_paused: bool = True

        # --- Состояние управления GUI ---
        # 'state', 'stability', 'mi', 'structural', 'edit'
        self.current_view_mode = "state"
        self.show_web_overlay = False

        # --- Состояние для MI-пейджинга ---
        self.mi_probe_page: int = 1
        self.current_mi_page_links: Optional[dict] = None
        self.current_structural_links = None

    def setup_simulation(self, config: SimulationConfig) -> None:
        """
        Настраивает и инициализирует новый мир для симуляции.
        """

        self.config = config

        universe = self.sim_service.setup_simulation(config)  # Теперь делегируем setup сервису

        self.web_topology = universe.web_topology
        self.non_local_web = universe.non_local_web

        # Инициализируем stability_map на основе grid_size (без current_state_view)
        self.stability_map = np.zeros((config.grid_size, config.grid_size), dtype=np.float32)

        self.iteration = 0
        self.is_paused = True  # Всегда начинаем на паузе

        self.analysis_service.reset_for_new_run(
            config=self.config.analysis,
            grid_size=config.grid_size,
        )
        logger.info(f"Orchestrator: Simulation '{config.key}' is set up and ready.")

    def run_single_step(self) -> RenderPayload:
        """
        Выполняет один шаг симуляции и анализа.
        Возвращает пакет данных, необходимый для отрисовки, или None, если на паузе.
        """

        # Нельзя шагать без настроенной симуляции
        if self.config is None:
            self.is_paused = True
            return None

        if self.is_paused:
            return None

        # 1. Делегируем шаг симуляции сервису (получаем prev и current)
        step_result = self.sim_service.run_step(self.config.rules)
        self.iteration = step_result.iteration
        current_state_1d = step_result.next_state
        prev_state_1d = step_result.prev_state

        # 2. Получаем 2D view от сервиса
        current_state_view = self.sim_service.get_current_state_view()

        # 3. Аналитика
        metrics = self.analysis_service.calculate_metrics(
            current_state_1d=current_state_1d, prev_state_1d=prev_state_1d, iteration=self.iteration
        )

        self.analysis_service.update_history(current_state_1d)

        prev_state_view = (
            prev_state_1d.reshape((self.config.grid_size, self.config.grid_size))
            if prev_state_1d is not None
            else None
        )
        self.stability_map = self.analysis_service.update_stability_map(
            current_map=self.stability_map, current_state=current_state_view, prev_state=prev_state_view
        )

        self.last_metrics = metrics

        # 4. Собираем payload
        return RenderPayload(
            state=current_state_view,
            metrics=metrics,
            stability_map=self.stability_map,
            iteration=self.iteration,
            is_paused=self.is_paused,
            view_mode=self.current_view_mode,
            mi_links=self.current_mi_page_links,
            structural_links=self.current_structural_links,
            show_web_overlay=self.show_web_overlay,
            non_local_web_links=self.analysis_service.get_web_links(self.non_local_web)
            if self.show_web_overlay
            else None,
        )

    def toggle_pause(self, state: Optional[bool] = None) -> None:
        """Теперь может принимать состояние (True=пауза, False=плей)."""
        # Нельзя запустить RUNNING, если симуляция не настроена
        if state is False and self.config is None:
            self.is_paused = True
            logger.error("Orchestrator: Cannot RUN — simulation not set up (config is None).")
            return

        if state is not None:
            # state=True => pause, state=False => run
            self.is_paused = state
        else:
            # toggle
            if self.is_paused is True:
                # going to RUN
                if self.config is None:
                    self.is_paused = True
                    logger.error("Orchestrator: Cannot RUN — simulation not set up (config is None).")
                    return
                self.is_paused = False
            else:
                self.is_paused = True
        logger.info(f"Orchestrator: Simulation {'PAUSED' if self.is_paused else 'RUNNING'}")

    def flip_cell(self, x: int, y: int) -> None:
        try:
            self.sim_service.flip_cell(x, y)
            logger.info(f"Orchestrator: Flipped cell at ({x}, {y})")
        except Exception as e:
            logger.error(f"Orchestrator: Failed to flip cell at ({x}, {y}): {e}")

    def set_view_mode(self, mode: str) -> None:
        self.current_view_mode = mode
        logger.info(f"Orchestrator: View mode set to '{mode}'")

    def toggle_web_overlay(self) -> None:
        self.show_web_overlay = not self.show_web_overlay
        logger.info(f"Orchestrator: Web overlay {'ON' if self.show_web_overlay else 'OFF'}")

    def request_mi_analysis(self) -> None:
        """
        Метод-команда для запуска MI-анализа.
        Теперь он просто делегирует вычисление сервису.
        """
        if not self.analysis_service.is_mi_ready:
            logger.warning("Orchestrator: MI analysis requested, but service is not ready.")
            return

        self.set_view_mode("mi")
        self.toggle_pause(True)

        # --- УПРОЩЕННАЯ ЛОГИКА ---
        max_pages = self.config.analysis.mi.max_pages
        if self.mi_probe_page > max_pages:
            self.mi_probe_page = 1

        # Делегируем вычисление и выбор зондов сервису
        links = self.analysis_service.run_mi_analysis_for_page(
            stability_map=self.stability_map,
            page_num=self.mi_probe_page,
        )

        self.current_mi_page_links = links
        logger.info(f"Orchestrator: MI Analysis complete for page {self.mi_probe_page}.")

        self.mi_probe_page += 1

    def request_structural_links(self) -> None:
        self.set_view_mode("structural")
        if not self.current_mi_page_links:
            logger.warning("Orchestrator: Run MI analysis ('m') first to select probes.")
            return

        probe_indices = list(self.current_mi_page_links.keys())

        # Делегируем получение связей сервису (он сам разберется с кэшем)
        links = self.analysis_service.get_structural_links(probe_indices=probe_indices, web_topology=self.web_topology)
        self.current_structural_links = links

    def get_current_payload(self) -> RenderPayload:
        """
        Возвращает текущее состояние без выполнения шага симуляции.
        Нужен для перерисовки интерфейса на паузе.
        """
        current_state_view = self.sim_service.get_current_state_view()

        metrics = self.last_metrics if hasattr(self, "last_metrics") else {}

        return RenderPayload(
            state=current_state_view,
            metrics=metrics,
            stability_map=self.stability_map,
            iteration=self.iteration,
            is_paused=self.is_paused,
            view_mode=self.current_view_mode,
            mi_links=self.current_mi_page_links,
            structural_links=self.current_structural_links,
            show_web_overlay=self.show_web_overlay,
            non_local_web_links=self.analysis_service.get_web_links(self.non_local_web)
            if self.show_web_overlay
            else None,
        )
