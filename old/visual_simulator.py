import numpy as np
import matplotlib.pyplot as plt
from numba.typed import List
import time

from core_engine.src.universe_gen import generate_universe
from app.services.analysis_service import AnalyticsEngine
from core_engine.src.simulation_step import simulation_step
from app.services.analysis_service import MutualInformationAnalyzer

def calculate_structural_links(probe_indices, web_topology):
    """Строит карту физических связей для заданных зондов."""
    links = {}
    
    for probe_idx in probe_indices:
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
             
            if i == 0 and is_first_probe:
                label = link_label
            else: 
                label = ""
                
            ax.plot([px, tx], [plot_py, plot_ty], '-', linewidth=linewidth, color=link_color, alpha=alpha, label=label)

def on_key_press(event):
    """
    Функция для обработки нажатия клавиш
    """
    global is_paused, simulation_speed_index, current_view_mode, last_probe_indices, information_links, structural_links, show_web_overlay, web_overlay_cache, information_links_cache, structural_links_cache, MAX_PAGES, mi_probe_page, current_mi_page
    
    # Пауза
    if event.key == ' ':
        is_paused = not is_paused
        status = "PAUSED" if is_paused else "RUNNING"
        print(f"Simulation {status}")
    
    # Увеличение скорости
    elif event.key == 'right':
        simulation_speed_index = max(0, simulation_speed_index - 1)
        print(f"Speed increased. Pause: {speeds[simulation_speed_index]}s")
    
    # Уменьшение скорости
    elif event.key == 'left':
        simulation_speed_index = min(len(speeds) - 1, simulation_speed_index + 1)
        print(f"Speed decreased. Pause: {speeds[simulation_speed_index]}s")
    
    # Карта стабильности (u - заглушка, т.к. s в matplotlib кнопка для сохранения)
    elif event.key == 'u':
        current_view_mode = 'stability'
        print("View mode: Stability Map")
    
    # Оверлей нелокальных связей
    elif event.key == 'w':
        show_web_overlay = not show_web_overlay
        print(f"Web Topology Overlay: {'ON' if show_web_overlay else 'OFF'}")

        if show_web_overlay and not web_overlay_cache:
            print("[Overlay] Visualizing non-local links...")
            web_overlay_cache.clear() #
            
            for i, non_local_neighbors in enumerate(non_local_web_topology):
                if non_local_neighbors:
                    web_overlay_cache[i] = [{'target_idx': neighbor} for neighbor in non_local_neighbors]
            
            print(f"[Overlay] Found {len(web_overlay_cache)} cells with non-local links.")
    
    # MI-Анализатор            
    elif event.key == 'm':
        is_paused = True
        
        # Если мы просмотрели все страницы, возвращаемся к первой
        if mi_probe_page > MAX_PAGES: 
            mi_probe_page = 1
            
        print(f"\nSwitched to MI Probe Page {mi_probe_page}")
        current_view_mode = 'mi'

        success = False
        # Проверяем, есть ли уже данные для этой страницы в кеше
        if mi_probe_page not in information_links_cache:
            
            if mi_analyzer.is_buffer_full:
                print(f"[MI Analysis] Page {mi_probe_page} not in cache. Calculating...")
                start_t = time.time()

                # 1. Получаем ПОЛНЫЙ рейтинг всех ячеек по активности
                flat_stability_map = stability_map.flatten()
                sorted_indices = np.argsort(flat_stability_map)[::-1]
                
                # 2. Выбираем "срез" для нашей текущей страницы
                start_index = (mi_probe_page - 1) * MI_NUM_PROBES
                end_index = start_index + MI_NUM_PROBES
                probe_indices_for_page = sorted_indices[start_index:end_index]
                
                # 3. Запускаем анализ для этого среза
                page_links = mi_analyzer.run_analysis(
                    stability_map=stability_map,
                    probe_indices=probe_indices_for_page,
                    max_lag=MI_MAX_LAG,
                    top_n=MI_TOP_N
                )
                
                # 4. Сохраняем результат в кеш
                information_links_cache[mi_probe_page] = page_links
                
                print(f"[MI Analysis] Page {mi_probe_page} calculated in {time.time() - start_t:.2f} seconds.")
                success = True
            else:
                print("[MI Analysis] Cannot run: history buffer is not full.")
                
        else:
            print(f"[MI Analysis] Page {mi_probe_page} loaded from cache.")
            success = True
            
        # меняем страницу для следующего нажатия
        if success:
            current_mi_page = mi_probe_page
            mi_probe_page += 1
        
    # Структурные связи
    elif event.key == 'g':
        is_paused = True
        current_view_mode = 'structural'
        print(f"View mode: Structural Graph for MI Probe Page {current_mi_page}")

        if current_mi_page not in structural_links_cache:
            
            if current_mi_page in information_links_cache:
                print(f"[Structural Analysis] Page {current_mi_page} not in cache. Calculating...")
                # Берем зонды из соответствующей страницы MI-анализа
                probe_indices_from_mi = list(information_links_cache[current_mi_page].keys())
                structural_links_cache[current_mi_page] = calculate_structural_links(probe_indices_from_mi, web_topology)
                
            else:
                print("[Structural Analysis] Cannot run: Run MI analysis ('m') for this page first.")
                current_view_mode = 'stability'
                
        else:
                print(f"[Structural Analysis] Page {current_mi_page} loaded from cache.")
    
    # Очищение буфера MI (Тоже заглушка)
    elif event.key == 't':
        is_paused = True
        mi_probe_page = 1
        mi_analyzer.is_buffer_full = False
        information_links_cache.clear()
        structural_links_cache.clear()
        mi_analyzer.history.clear()
        print('Discard buffer')
    
    # Запись в лог
    elif event.key == 'l':
            print(f"\n[Analytics] Saving metrics log...")
            analytics_engine.save_log_to_csv(LOG_FILE_NAME)

def on_click(event):
    """
    Инвертирует состояние клетки при нажатии
    """
    global current_state
    
    if event.inaxes != ax_state: 
        return
    
    try:
        x, y = int(round(event.xdata)), int(round(event.ydata))
        
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
            current_state[y, x] = 1 - current_state[y, x]
            if show_debug:
                print(f"Flipped cell at ({x}, {y})")
            img_state.set_data(current_state)
            fig.canvas.draw_idle()
            
    except (TypeError, ValueError):
        pass

if __name__ == "__main__":
    
    # --- НАСТРОЙКИ СИМУЛЯЦИИ ---
    KEY = "ChaosEdge1"
    GRID_SIZE = 128
    LOCAL_K = 4
    NONLOCAL_K = 3
    NONLOCAL_PROB = 0.2
    RECIPROCITY_F = 0.8
    
    BIRTH_NUMS = (3,4)
    SURVIVE_RULES = (2,4)
 
    # Настройки Карты Стабильности
    STABILITY_INCREMENT = 5
    STABILITY_DECAY = 1
    STABILITY_THRESHOLD = 3
    
    # --- Настройки MI Анализатора ---
    MI_ANALYSIS_ENABLED = True
    MI_HISTORY_DEPTH = 1024          # Сколько шагов помнить. 1024 - хорошее начало.
    MI_NUM_PROBES = 20              # Сколько "зондов" использовать.
    MI_MAX_LAG = 50                 # Макс. задержка в итерациях.
    MI_TOP_N = 5                    # Сколько лучших связей показывать для каждого зонда.
    
    # --- ПЕРЕМЕННЫЕ ДЛЯ ПЕЙДЖИНАЦИИ MI ---
    mi_probe_page = 1               # Текущая "страница" зондов
    information_links_cache = {} 
    structural_links_cache = {}
    MAX_PAGES = 5

    # --- ПЕРЕМЕННЫЕ ДЛЯ ИНТЕРАКТИВНОСТИ ---
    is_paused = True                # Пауза при запуске
    is_clear = False                 # Без генерации при запуске (чистое поле)
    show_web_overlay = False
    speeds = [0.5, 0.2, 0.1, 0.05, 0.01, 0.001] 
    simulation_speed_index = 4
    show_debug = False              # Показывать системные уведомления
    
    # --- ПЕРЕМЕННЫЕ ДЛЯ КЕШИРОВАНИЯ И РЕЖИМОВ ---
    current_view_mode = 'stability' # 'stability', 'mi', 'structural'
    information_links = {}          # Кеш для результатов MI
    web_overlay_cache = {}
    structural_links = {}
    last_probe_indices = None
    current_mi_page = 0
    
    TRACK_METRICS = ['density', 'delta', 'compression', 'shannon_entropy', 'fractal_dimension']
    analytics_engine = AnalyticsEngine(metrics_to_calculate=TRACK_METRICS)
    LOG_FILE_NAME = f"results/log_{KEY}_{GRID_SIZE}x{GRID_SIZE}.csv"

    # --- ГЕНЕРАЦИЯ СЕТКИ И ПАУТИНЫ ---
    initial_state_2d, web_topology, non_local_web_topology  = generate_universe( 
        master_key=KEY, size=GRID_SIZE, local_k=LOCAL_K, 
        nonlocal_k=NONLOCAL_K, nonlocal_prob=NONLOCAL_PROB,
        reciprocity_f=RECIPROCITY_F, is_clear=is_clear
    )
    
    # Конвертация web_topology для Numba
    web_typed = List()  
    for sublist in web_topology:
        web_typed.append(List(sublist))
        
    # --- ИНИЦИАЛИЗИРУЕМ MI-АНАЛИЗАТОР ---    
    if MI_ANALYSIS_ENABLED:
        mi_analyzer = MutualInformationAnalyzer(grid_size=GRID_SIZE, history_depth=MI_HISTORY_DEPTH)

    current_state = initial_state_2d.copy()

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
    print("'t': Clear MI history buffer")
    print("'l': Save metrics log to CSV")
    
    iteration = 0
    prev_state_1d = None 
    total_cells = GRID_SIZE * GRID_SIZE
    hot_cmap = plt.get_cmap('hot')
    changed_mask = np.zeros_like(current_state, dtype=bool)

# --- ЖИЗНЬ СИМУЛЯЦИИ ---
    while True:
        try:
            current_metrics = {}
            if not is_paused:
                # Сохраняем предыдущее состояние
                prev_state_1d = current_state.flatten()

                # 1. Делаем шаг симуляции
                next_state_1d = simulation_step(prev_state_1d, web_typed, SURVIVE_RULES, BIRTH_NUMS)
                current_state = next_state_1d.reshape((GRID_SIZE, GRID_SIZE))

                # 2. Считываем метрики только после реального шага
                current_metrics = analytics_engine.step(
                    current_state.flatten(), 
                    prev_state_1d, 
                    iteration
                )

                # 3. Обновляем вспомогательные системы
                if MI_ANALYSIS_ENABLED:
                    mi_analyzer.update_history(next_state_1d)
                
                changed_mask = (prev_state_1d.reshape((GRID_SIZE, GRID_SIZE)) != current_state)
                stability_map[changed_mask] += STABILITY_INCREMENT
                stability_map[~changed_mask] = np.maximum(0, stability_map[~changed_mask] - STABILITY_DECAY)
                
                iteration += 1
            
            # 4. Формируем заголовок из последних актуальных метрик
            title_text = f"Iter: {iteration}"
            if current_metrics:
                parts = []

                for k in TRACK_METRICS:
                    if k in current_metrics:
                        v = current_metrics[k]
                        
                        if k in ['density', 'delta']:
                            parts.append(f"{k.capitalize()}: {v:.2%}")
                            
                        elif k in ['compression', 'shannon_entropy', 'fractal_dimension']:
                            parts.append(f"{k.capitalize()}: {v:.3f}")
                            
                        else: # Для будущих метрик без специального форматирования
                            parts.append(f"{k.capitalize()}: {v}")
                
                metrics_str = " | ".join(parts)
                last_metrics_str = metrics_str
            
            # Если на паузе, показываем последние известные метрики
            if 'last_metrics_str' in locals():
                title_text += f" | {last_metrics_str}"

            if is_paused: 
                title_text += " [PAUSED]"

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
                
                color_map_display[static_alive_mask] = [0, 0, 1]

                if np.any(active_alive_mask):
                    active_temps = stability_map[active_alive_mask]
                    max_temp = np.max(active_temps)
                    
                    if max_temp == 0:
                        max_temp = 1.0
                    
                    normalized_temp = active_temps / max_temp
                    colors = hot_cmap(normalized_temp)[:, :3]
                    color_map_display[active_alive_mask] = colors
                
                ax_stability.imshow(color_map_display, interpolation='none')
                ax_stability.set_title("Stability Map (Blue=Static, Red/Yellow=Active)")

            elif current_view_mode == 'mi':
                links_to_draw = information_links_cache.get(current_mi_page, {})

                probe_color = plt.cm.spring(current_mi_page / MAX_PAGES)
                link_color = plt.cm.cool(current_mi_page / MAX_PAGES)

                draw_links(ax_stability, links_to_draw, GRID_SIZE, probe_color, link_color, f'MI Page {current_mi_page}')
                ax_stability.set_title(f"Mutual Information Links (Page {current_mi_page})")

            elif current_view_mode == 'structural':
                links_to_draw = structural_links_cache.get(current_mi_page, {})
                probe_color = plt.cm.spring(current_mi_page / 5.0)
                link_color = 'lime'
                
                draw_links(ax_stability, links_to_draw, GRID_SIZE, probe_color, link_color, f'Struct. Page {current_mi_page}')
                ax_stability.set_title(f"Structural Links (Page {current_mi_page})")

            if show_web_overlay and web_overlay_cache:
                draw_links(ax_state, web_overlay_cache, GRID_SIZE, 'orange', 'orange', '', probe_label="", linewidth=1.0, alpha=0.5)
                draw_links(ax_stability, web_overlay_cache, GRID_SIZE, 'orange', 'orange', '', probe_label="", linewidth=1.0, alpha=0.5)

            ax_state.set_xlim(-0.5, GRID_SIZE - 0.5)
            ax_state.set_ylim(-0.5, GRID_SIZE - 0.5)
            ax_stability.set_xlim(-0.5, GRID_SIZE - 0.5)
            ax_stability.set_ylim(-0.5, GRID_SIZE - 0.5)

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