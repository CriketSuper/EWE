import matplotlib.pyplot as plt
import numpy as np
import time

# Импортируем наши новые компоненты
from app.backend.orchestrator import SimulationOrchestrator
from app.services.analysis_service import LocalPythonAnalysisService
from app.services.simulation_service import LocalPythonSimulationService
from contracts.data_models import SimulationConfig

# --- ШАГ 1: ВОЗВРАЩАЕМ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ИЗ СТАРОГО КОДА ---


class SimulatorApp:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self.fig, (self.ax_state, self.ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.force_update_next_frame  = False
        plt.ion()
        plt.show()

    def on_click(self, event):
        if not self.orchestrator:
            return
            
        # Обрабатываем клик только на левой панели (состояние)
        if event.inaxes == self.ax_state:
            if event.xdata is not None and event.ydata is not None:
                x = int(round(event.xdata))
                y = int(round(event.ydata))
                
                grid_size = self.orchestrator.config.grid_size
                if 0 <= x < grid_size and 0 <= y < grid_size:
                    self.orchestrator.flip_cell(x, y)
                    self.force_update_next_frame = True

    def on_key_press(self, event):
        if not self.orchestrator:
            return

        if event.key == " ":
            orchestrator.toggle_pause()
        elif event.key == "m":
            self.orchestrator.request_mi_analysis()
            self.force_update_next_frame = True # Ставим флаг!
        elif event.key == "u":
             self.orchestrator.set_view_mode("stability")
             self.force_update_next_frame = True
        elif event.key == "g":
            orchestrator.request_structural_links()
            self.force_update_next_frame = True
        elif event.key == "w":
            orchestrator.toggle_web_overlay()
            self.force_update_next_frame = True
        # elif event.key == 't':
        #     orchestrator.clear_analysis_caches()

    def run(self):
        while True:
            try:
                payload = None
                
                if not self.orchestrator.is_paused:
                    payload = self.orchestrator.run_single_step()
                elif self.force_update_next_frame: # Если на паузе, но мы попросили обновить
                    payload = self.orchestrator.get_current_payload()
                    self.force_update_next_frame = False
                
                if payload:
                    last_payload = payload

                if last_payload:
                    # Очищаем оси в любом случае, чтобы подготовиться к новой отрисовке
                    self.ax_state.clear()
                    self.ax_stability.clear()

                    # --- Весь ваш код отрисовки теперь здесь, и он использует last_payload ---
                    title = f"Iter: {last_payload.iteration}"
                    if last_payload.metrics:
                        title += f" | Density: {last_payload.metrics.get('density', 0):.2%}"
                    # Важно: используем состояние паузы из оркестратора, а не из payload,
                    # так как payload мог быть сгенерирован на предыдущем шаге
                    if orchestrator.is_paused:
                        title += " [PAUSED]"

                    self.ax_state.set_title(title)
                    self.ax_state.imshow(last_payload.state, cmap="gray_r", vmin=0, vmax=1, interpolation="none")

                    # Отрисовка правой панели...
                    view_mode = last_payload.view_mode

                    if view_mode == "stability":
                        self.ax_stability.set_title("Stability Map (Blue=Static, Red/Yellow=Active)")
                        color_map_display = np.zeros((config.grid_size, config.grid_size, 3), dtype=np.float32)
                        alive_mask = last_payload.state == 1
                        stability_map = last_payload.stability_map
                        stability_threshold = orchestrator.config.analysis.stability.threshold
                        static_alive_mask = alive_mask & (stability_map <= stability_threshold)
                        active_alive_mask = alive_mask & (stability_map > stability_threshold)
                        color_map_display[static_alive_mask] = [0, 0, 1]

                        if np.any(active_alive_mask):
                            hot_cmap = plt.get_cmap("hot")
                            active_temps = stability_map[active_alive_mask]
                            max_temp = np.max(active_temps) if active_temps.size > 0 else 1.0
                            if max_temp == 0:
                                max_temp = 1.0
                            normalized_temp = active_temps / max_temp
                            colors = hot_cmap(normalized_temp)[:, :3]
                            color_map_display[active_alive_mask] = colors

                        self.ax_stability.imshow(color_map_display, interpolation="none")

                    elif view_mode == "mi":
                        page_num = (
                            orchestrator.mi_probe_page - 1
                            if orchestrator.mi_probe_page > 1
                            else orchestrator.config.analysis.mi.max_pages
                        )
                        self.ax_stability.set_title(f"Mutual Information Links (Page {page_num})")

                        if last_payload.mi_links:
                            probe_color = plt.cm.spring(page_num / orchestrator.config.analysis.mi.max_pages)
                            link_color = plt.cm.cool(page_num / orchestrator.config.analysis.mi.max_pages)
                            draw_links(
                                self.ax_stability,
                                last_payload.mi_links,
                                config.grid_size,
                                probe_color,
                                link_color,
                                f"MI Page {page_num}",
                            )

                    elif view_mode == "structural":
                        page_num = (
                            orchestrator.mi_probe_page - 1
                            if orchestrator.mi_probe_page > 1
                            else orchestrator.config.analysis.mi.max_pages
                        )
                        self.ax_stability.set_title(f"Structural Links (for MI Page {page_num})")

                        if last_payload.structural_links:
                            probe_color = plt.cm.spring(page_num / orchestrator.config.analysis.mi.max_pages)
                            draw_links(
                                self.ax_stability,
                                last_payload.structural_links,
                                config.grid_size,
                                probe_color,
                                "lime",
                                f"Struct. Page {page_num}",
                            )

                    # --- Отрисовка оверлея (поверх обеих панелей) ---
                    if last_payload.show_web_overlay and last_payload.non_local_web_links:
                        draw_links(
                            self.ax_state,
                            last_payload.non_local_web_links,
                            config.grid_size,
                            "orange",
                            "orange",
                            "",
                            probe_label="",
                            linewidth=0.5,
                            alpha=0.4,
                        )
                        draw_links(
                            self.ax_stability,
                            last_payload.non_local_web_links,
                            config.grid_size,
                            "orange",
                            "orange",
                            "",
                            probe_label="",
                            linewidth=0.5,
                            alpha=0.4,
                        )

                    # Установка одинаковых пределов для осей
                    self.ax_state.set_xlim(-0.5, config.grid_size - 0.5)
                    self.ax_state.set_ylim(-0.5, config.grid_size - 0.5)
                    self.ax_stability.set_xlim(-0.5, config.grid_size - 0.5)
                    self.ax_stability.set_ylim(-0.5, config.grid_size - 0.5)

                    self.fig.canvas.draw_idle()

                self.fig.canvas.flush_events()
                time.sleep(0.001)

            except (KeyboardInterrupt, SystemExit):
                print("\nSimulation stopped.")
                break


def draw_links(
    ax, links_data, grid_size, probe_color, link_color, link_label, probe_label="Probe", linewidth=1.0, alpha=0.5
):
    """Универсальная функция для отрисовки карт связей."""
    is_first_probe = True
    for probe_idx, targets in links_data.items():
        py, px = divmod(probe_idx, grid_size)
        plot_py = grid_size - 1 - py
        ax.plot(px, plot_py, "o", markersize=5, color=probe_color, label=probe_label if is_first_probe else "")
        is_first_probe = False

        for i, target_info in enumerate(targets):
            ty, tx = divmod(target_info["target_idx"], grid_size)
            plot_ty = grid_size - 1 - ty
            label = link_label if i == 0 and is_first_probe else ""
            ax.plot([px, tx], [plot_py, plot_ty], "-", linewidth=linewidth, color=link_color, alpha=alpha, label=label)


# --- ОСНОВНОЙ КОД ---
if __name__ == "__main__":
    # 0. Настраиваем логирование
    from app.config import setup_logging
    setup_logging()

    # 1. Создаем конфигурацию
    config = SimulationConfig(
        grid_size=64, mi_history_depth=128, nonlocal_k=2, nonlocal_prob=0.05
    )  # Увеличим размер для наглядности

    # 2. Создаем и "внедряем" зависимости (сервисы)
    sim_service = LocalPythonSimulationService()
    analysis_service = LocalPythonAnalysisService()
    orchestrator = SimulationOrchestrator(sim_service, analysis_service)

    # 3. Запускаем симуляцию
    orchestrator.setup_simulation(config)
    orchestrator.toggle_pause(False)  # Сразу снимаем с паузы для старта

    # --- ШАГ 3: ПОЛНОСТЬЮ ПЕРЕРАБАТЫВАЕМ ГЛАВНЫЙ ЦИКЛ ---
    app = SimulatorApp(orchestrator)
    app.run()
