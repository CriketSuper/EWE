import numpy as np
import matplotlib.pyplot as plt
from numba.typed import List
import zlib
import time
import random

from universe_gen import generate_universe
from simulator_core import simulation_step
from deep_analysis import MutualInformationAnalyzer

# --- НОВАЯ ФУНКЦИЯ: Построение "Карты Дорог" ---
def calculate_structural_links(probe_indices, web_topology):
    """Строит карту физических связей для заданных зондов."""
    links = {}
    for probe_idx in probe_indices:
        # Просто берем прямых соседей из web_topology
        neighbors = web_topology[probe_idx]
        links[probe_idx] = [{'target_idx': neighbor} for neighbor in neighbors]
    return links

def draw_links(ax, links_data, grid_size, probe_color, link_color, link_label, probe_label="Probe", linewidth=1.0, alpha=0.5):
    """
    Универсальная функция для отрисовки карт связей.
    Теперь с настраиваемой толщиной и прозрачностью.
    """
    is_first_probe = True
    for probe_idx, targets in links_data.items():
        py, px = divmod(probe_idx, grid_size)
        plot_py = grid_size - 1 - py
        ax.plot(px, plot_py, 'o', markersize=5, color=probe_color, label=probe_label if is_first_probe else "")
        is_first_probe = False
        
        for i, target_info in enumerate(targets):
            ty, tx = divmod(target_info['target_idx'], grid_size)
            plot_ty = grid_size - 1 - ty
            # Убираем зависимость от mi_strength, используем фиксированную толщину
            label = link_label if i == 0 and is_first_probe else ""
            ax.plot([px, tx], [plot_py, plot_ty], '-', linewidth=linewidth, color=link_color, alpha=alpha, label=label)

if __name__ == "__main__":
    
    # --- НАСТРОЙКИ СИМУЛЯЦИИ ---
    KEY = "MemoryShort"
    GRID_SIZE = 64
    LOCAL_K = 8
    CHAOS_K = 2
    CHAOS_PROBABILITY = 0.002
    RECIPROCITY_F = 1.0
    
    BIRTH_NUMS = (3,4)
    SURVIVE_RULES = (1,4)
 
    # Настройки Карты Стабильности
    STABILITY_INCREMENT = 5
    STABILITY_DECAY = 1
    STABILITY_THRESHOLD = 3
    
    # --- НОВЫЙ БЛОК: Настройки MI Анализатора ---
    MI_ANALYSIS_ENABLED = True
    MI_HISTORY_DEPTH = 1024  # Сколько шагов помнить. 1024 - хорошее начало.
    MI_NUM_PROBES = 40       # Сколько "зондов" использовать.
    MI_MAX_LAG = 50          # Макс. задержка в итерациях.
    MI_TOP_N = 3            # Сколько лучших связей показывать для каждого зонда.

    # --- ПЕРЕМЕННЫЕ ДЛЯ ИНТЕРАКТИВНОСТИ ---
    is_paused = True
    is_clear = False
    show_web_overlay = False
    speeds = [0.5, 0.2, 0.1, 0.05, 0.01, 0.001] 
    simulation_speed_index = 4
    
    # --- НОВЫЕ ПЕРЕМЕННЫЕ ДЛЯ КЕШИРОВАНИЯ И РЕЖИМОВ ---
    current_view_mode = 'stability' # 'stability', 'mi', 'structural'
    information_links = {}          # Кеш для результатов MI
    web_overlay_cache = {}
    structural_links = {}
    last_probe_indices = None       # Храним зонды для консистентности

    initial_state_2d, web_topology, non_local_web_topology  = generate_universe( 
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        chaos_k=CHAOS_K, chaos_probability=CHAOS_PROBABILITY,
        reciprocity_f=RECIPROCITY_F, is_clear=is_clear
    )
    
    web_typed = List()  
    for sublist in web_topology:
        web_typed.append(List(sublist))
        
    if MI_ANALYSIS_ENABLED:
        mi_analyzer = MutualInformationAnalyzer(grid_size=GRID_SIZE, history_depth=MI_HISTORY_DEPTH)

    current_state = initial_state_2d.copy()

    def on_key_press(event):
        global is_paused, simulation_speed_index, current_view_mode, information_links, structural_links, last_probe_indices, show_web_overlay, web_overlay_cache
        if event.key == ' ':
            is_paused = not is_paused
            status = "PAUSED" if is_paused else "RUNNING"
            print(f"Simulation {status}")
        
        elif event.key == 'right':
            simulation_speed_index = max(0, simulation_speed_index - 1)
            print(f"Speed increased. Pause: {speeds[simulation_speed_index]}s")
        
        elif event.key == 'left':
            simulation_speed_index = min(len(speeds) - 1, simulation_speed_index + 1)
            print(f"Speed decreased. Pause: {speeds[simulation_speed_index]}s")
        
        elif event.key == 'u':
            current_view_mode = 'stability'
            print("View mode: Stability Map")
            
        elif event.key == 'w':
            show_web_overlay = not show_web_overlay
            print(f"Web Topology Overlay: {'ON' if show_web_overlay else 'OFF'}")

            if show_web_overlay and not web_overlay_cache:
                print("[Overlay] Visualizing non-local links...")
                # --- НОВАЯ СУПЕР-ПРОСТАЯ ЛОГИКА ---
                # Мы просто берем готовый список нелокальных связей!
                web_overlay_cache.clear() # Очищаем старый кеш
                for i, non_local_neighbors in enumerate(non_local_web_topology):
                    if non_local_neighbors: # Если у ячейки есть нелокальные соседи
                        web_overlay_cache[i] = [{'target_idx': neighbor} for neighbor in non_local_neighbors]
                
                print(f"[Overlay] Found {len(web_overlay_cache)} cells with non-local links.")
                 
        elif event.key == 'm':
            # Если мы уже в режиме MI, выключаем его (возвращаемся к стабильности)
            if current_view_mode == 'mi':
                current_view_mode = 'stability'
                print("View mode: Switched back to Stability Map")
                return
            
            # Иначе, включаем режим MI
            current_view_mode = 'mi'
            print("View mode: Mutual Information")
            is_paused = True # Всегда ставим на паузу при анализе
            
            # Вычисляем, если кеш пуст
            if not information_links:
                if mi_analyzer.is_buffer_full:
                    print("\n[MI Analysis] Starting...")
                    start_t = time.time()
                    if last_probe_indices is None:
                        flat_stability_map = stability_map.flatten()
                        last_probe_indices = np.argsort(flat_stability_map)[::-1][:MI_NUM_PROBES]
                    information_links = mi_analyzer.run_analysis(stability_map, probe_indices=last_probe_indices, max_lag=MI_MAX_LAG, top_n=MI_TOP_N)
                    print(f"[MI Analysis] Finished in {time.time() - start_t:.2f} seconds.")
                else:
                    print("\n[MI Analysis] Cannot run: history buffer is not full yet.")
        
        elif event.key == 'g':
            # Если мы уже в режиме G, выключаем его
            if current_view_mode == 'structural':
                current_view_mode = 'stability'
                print("View mode: Switched back to Stability Map")
                return

            # Иначе, включаем режим G
            current_view_mode = 'structural'
            print("View mode: Structural Graph")
            is_paused = True

            # Вычисляем, если кеш пуст
            if not structural_links:
                if last_probe_indices is None: # Сначала нужно выбрать зонды через 'm'
                    print("[Structural Analysis] Cannot run: Run MI analysis ('m') first to select probes.")
                    current_view_mode = 'stability' # Возвращаемся, так как нечего показывать
                    return
                print("[Structural Analysis] Calculating structural links for current probes...")
                structural_links = calculate_structural_links(last_probe_indices, web_topology)

    def on_click(event):
        global current_state
        if event.inaxes != ax_state: return
        try:
            x, y = int(round(event.xdata)), int(round(event.ydata))
            if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                current_state[y, x] = 1 - current_state[y, x]
                print(f"Flipped cell at ({x}, {y})")
                img_state.set_data(current_state)
                fig.canvas.draw_idle()
        except (TypeError, ValueError):
            pass

    print("Setting up visualization...")
    fig, (ax_state, ax_stability) = plt.subplots(1, 2, figsize=(20, 10))
    fig.tight_layout(pad=3.0)

    # Подключаем обработчики событий к фигуре
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    fig.canvas.mpl_connect('button_press_event', on_click)
    
    # Основные изображения
    img_state = ax_state.imshow(current_state, cmap='gray_r', vmin=0, vmax=1, interpolation='none')
    stability_map = np.zeros_like(current_state, dtype=np.float32)
    color_map_display = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
    img_stability = ax_stability.imshow(color_map_display, interpolation='none')

    plt.ion()
    plt.show()

    print("\n--- INTERACTIVE CONTROLS ---")
    print("Spacebar: Pause / Resume")
    print("Arrows: Change Speed")
    print("Mouse Click: Flip cell state")
    print("'s': Show Stability Map")
    print("'m': Show/Calculate Mutual Information map")
    print("'g': Show Structural Graph map (run 'm' first)")
    
    iteration = 0
    total_cells = GRID_SIZE * GRID_SIZE
    hot_cmap = plt.get_cmap('hot')
    
    density, delta, compression = 0, 0, 0

# --- НАЧАЛО БЛОКА ДЛЯ ПОЛНОЙ ЗАМЕНЫ ---
    while True:
        try:
            # --- Блок симуляции (если не на паузе) ---
            if not is_paused:
                state_1d = current_state.flatten()
                next_state_1d = simulation_step(state_1d, web_typed, SURVIVE_RULES, BIRTH_NUMS)
                next_state_2d = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))

                if MI_ANALYSIS_ENABLED:
                    mi_analyzer.update_history(next_state_1d)
                
                changed_mask = (current_state != next_state_2d)
                stability_map[changed_mask] += STABILITY_INCREMENT
                stability_map[~changed_mask] = np.maximum(0, stability_map[~changed_mask] - STABILITY_DECAY)
                
                current_state = next_state_2d
                iteration += 1

            # --- Общий блок отрисовки (всегда выполняется) ---

            # 1. Обновляем метрики и заголовки
                      # --- Общий блок отрисовки (всегда выполняется) ---

          # 1. Обновляем метрики и заголовки
            density = np.sum(current_state) / total_cells
            # `changed_mask` существует только если была итерация
            if 'changed_mask' in locals() and not is_paused:
                delta = np.sum(changed_mask) / total_cells
            else:
                delta = 0.0
            compression = len(zlib.compress(current_state.tobytes())) / total_cells
            title_text = f"Iter: {iteration} | Density: {density:.2%} | Delta: {delta:.2%} | Comp: {compression:.3f}"
            if is_paused: title_text += " [PAUSED]"

            # Очищаем оси перед перерисовкой
            ax_state.clear()
            ax_stability.clear()

            # Рисуем левую панель (состояние)
            ax_state.imshow(current_state, cmap='gray_r', vmin=0, vmax=1, interpolation='none')
            ax_state.set_title(title_text)

            # Рисуем правую панель в зависимости от режима
            if current_view_mode == 'stability':
                color_map_display.fill(0)
                alive_mask = (current_state == 1)
                static_alive_mask = alive_mask & (stability_map <= STABILITY_THRESHOLD)
                active_alive_mask = alive_mask & (stability_map > STABILITY_THRESHOLD)
                
                color_map_display[static_alive_mask] = [0, 0, 1] # Синий для статичных

                if np.any(active_alive_mask):
                    active_temps = stability_map[active_alive_mask]
                    max_temp = np.max(active_temps)
                    if max_temp == 0: max_temp = 1.0 # Защита от деления на ноль
                    
                    normalized_temp = active_temps / max_temp
                    colors = hot_cmap(normalized_temp)[:, :3]
                    color_map_display[active_alive_mask] = colors
                
                ax_stability.imshow(color_map_display, interpolation='none')
                ax_stability.set_title("Stability Map (Blue=Static, Red/Yellow=Active)")

            elif current_view_mode == 'mi':
                ax_stability.imshow(np.zeros((GRID_SIZE, GRID_SIZE)), cmap='gray')
                if information_links: 
                    draw_links(ax_stability, information_links, GRID_SIZE, 'cyan', 'magenta', 'MI Link')
                ax_stability.set_title("Mutual Information Links")

            elif current_view_mode == 'structural':
                ax_stability.imshow(np.zeros((GRID_SIZE, GRID_SIZE)), cmap='gray')
                if structural_links:
                    draw_links(ax_stability, structural_links, GRID_SIZE, 'cyan', 'lime', 'Structural Link')
                ax_stability.set_title("Structural Links")

            # 4. Рисуем оверлей, если он включен (теперь прямо на основных осях)
            if show_web_overlay and web_overlay_cache:
                draw_links(ax_state, web_overlay_cache, GRID_SIZE, 'orange', 'orange', '', probe_label="", linewidth=1.0, alpha=0.5)
                draw_links(ax_stability, web_overlay_cache, GRID_SIZE, 'orange', 'orange', '', probe_label="", linewidth=1.0, alpha=0.5)

            # Обновляем холст
            fig.canvas.draw_idle()
            plt.pause(speeds[simulation_speed_index])
            
        except (KeyboardInterrupt, SystemExit):
            print(f"\nSimulation stopped by user at iteration {iteration}.")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            import traceback
            traceback.print_exc()
            break
    # --- КОНЕЦ БЛОКА ДЛЯ ПОЛНОЙ ЗАМЕНЫ ---