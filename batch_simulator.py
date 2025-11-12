import numpy as np
from numba.typed import List
import hashlib
import collections
import yaml
import pandas as pd
import time
import multiprocessing
from tqdm import tqdm
import itertools
import os

from core_engine.src.universe_gen import generate_universe
from app.services.analysis_service import AnalyticsEngine
from core_engine.src.simulation_step import simulation_step

def prepare_universes(experiments: list, cache_dir: str) -> list:
    """
    Фаза "Фабрики". Генерирует или находит в кеше файлы вселенных для всех экспериментов.
    """
    print(f"\n--- Phase 1: Preparing universes in '{cache_dir}' (single-threaded) ---")
    os.makedirs(cache_dir, exist_ok=True)
    
    jobs = []
    
    for config in tqdm(experiments, desc="Preparing Universes"):
        exp_id = config.get('id', 'unnamed_exp')
        universe_file = os.path.join(cache_dir, f"{exp_id}.npz")
        
        if not os.path.exists(universe_file):
            initial_state, web, _ = generate_universe(
                master_key=config['key'],
                size=config['grid_size'],
                local_k=config.get('local_k', 8),
                nonlocal_k=config.get('nonlocal_k', 0), 
                nonlocal_prob=config.get('nonlocal_prob', 0.0),
                reciprocity_f=config.get('reciprocity_f', 1.0),
                is_clear=False
            )
            
            web_as_object_array = np.array(web, dtype=object)

            np.savez_compressed(
                universe_file, 
                initial_state=initial_state, 
                web_topology=web_as_object_array
            )
            
        jobs.append({'config': config, 'universe_file': universe_file})
        
    return jobs

def run_simulation(job_config: dict):
    """
    Фаза "Конвейера". Запускает симуляцию для одного, уже сгенерированного мира.
    Эта функция спроектирована для запуска в отдельном процессе multiprocessing.
    """

    config = job_config['config']
    universe_file = job_config['universe_file']
    # Импорт из файла 
    exp_id = config.get('id', 'unknown')
    key = config.get('key', 'unknown_key')
    grid_size = config.get('grid_size', 128)
    local_k = config.get('local_k', 8)
    nonlocal_k = config.get('nonlocal_k', 0)
    nonlocal_prob = config.get('nonlocal_prob', 0.0)
    reciprocity_f = config.get('reciprocity_f', 1.0)
    
    birth_nums = tuple(config.get('birth_nums', []))
    
    if 'survive_nums' in config:
        survive_rules = tuple(config['survive_nums'])
        survive_rules_str = f"S{str(config['survive_nums'])}"
        
    elif 'survive_min' in config and 'survive_max' in config:
        survive_rules = (config['survive_min'], config['survive_max'])
        survive_rules_str = f"S{config['survive_min']}-{config['survive_max']}"
        
    else: # Правила "Жизни" по умолчанию
        survive_rules = (2, 3) 
        survive_rules_str = "S2-3"

    # --- Шаг 3: Настройка симуляции ---
    MAX_ITERATIONS = 100000
    MAX_HISTORY_SIZE = 100000 
    METRICS_INTERVAL = 100 
    
    TRACK_METRICS = ['density', 'delta', 'compression', 'shannon_entropy', 'fractal_dimension']
    analytics_engine = AnalyticsEngine(metrics_to_calculate=TRACK_METRICS)

    # --- Шаг 4: Загрузка "вселенной" с диска ---
    try:
        data = np.load(universe_file, allow_pickle=True)
        current_state = data['initial_state']
        web_topology = data['web_topology']
    except Exception as e:
        return {"id": exp_id, "error": f"Failed to load universe file: {e}"}

    # Конвертация `web_topology` в формат, понятный для Numba
    web_typed = List()
    
    for sublist in web_topology:
        web_typed.append(List(sublist))

    # Инициализация переменных для цикла
    history = collections.OrderedDict()
    final_status = "Chaotic"
    final_iteration = MAX_ITERATIONS
    cycle_length = 0
    prev_state_1d = None

    # --- Шаг 5: Основной цикл симуляции ---
    for iteration in range(MAX_ITERATIONS):
        # Проверка на "смерть" вселенной
        if np.sum(current_state) == 0:
            final_status, final_iteration = "Died", iteration
            break

        state_1d = current_state.flatten()
        
        # Проверка на цикл
        state_hash = hashlib.sha1(state_1d.tobytes()).hexdigest()
        if state_hash in history:
            previous_iteration = history[state_hash]
            cycle_len_found = iteration - previous_iteration
            
            if cycle_len_found == 1:
                final_status = "Static"
            else:
                final_status = "Oscillator"
                
            final_iteration, cycle_length = iteration, cycle_len_found
            break
        
        history[state_hash] = iteration
        
        if len(history) > MAX_HISTORY_SIZE:
            history.popitem(last=False)

        # Периодический сбор метрик
        if iteration % METRICS_INTERVAL == 0:
            analytics_engine.step(state_1d, prev_state_1d, iteration)
            
        # Шаг симуляции
        prev_state_1d = state_1d
        next_state_1d = simulation_step(state_1d, web_typed, survive_rules, birth_nums)
        current_state = next_state_1d.reshape((grid_size, grid_size))

    # --- Шаг 6: Финальный анализ и формирование результата ---
    # Добавляем метрики для последнего состояния, если оно не было посчитано
    if final_iteration % METRICS_INTERVAL != 0:
        analytics_engine.step(current_state.flatten(), prev_state_1d, final_iteration)

    avg_metrics = analytics_engine.get_averages()

    result_dict = {
        "id": exp_id, "key": key, "grid_size": grid_size,
        "local_k": local_k, "nonlocal_k": nonlocal_k, "nonlocal_prob": nonlocal_prob,
        "reciprocity_f": reciprocity_f,
        "birth_nums": str(birth_nums), "survive_rules": survive_rules_str,
        "final_status": final_status, "end_iteration": final_iteration,
        "cycle_length": cycle_length
    }
    
    # Динамически добавляем все посчитанные средние метрики
    for metric_name, avg_value in avg_metrics.items():
        result_dict[f"avg_{metric_name}"] = f"{avg_value:.4f}"

    return result_dict


if __name__ == "__main__":
    
    multiprocessing.freeze_support() # Дополнительная защита для Windows

    CONFIG_FILE = 'experiments/experiments2.yaml'
    RESULTS_FILE = 'results/full_results.xlsx'
    UNIVERSE_CACHE_DIR = 'universe_cache'
    
    print(f"Loading experiments from {CONFIG_FILE}...")
    
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
        
    experiments = list(itertools.chain.from_iterable(config_data.get('experiment_groups', {}).values()))
    
    print(f"Found {len(experiments)} experiments.")
    
    # --- ФАЗА 1: "ФАБРИКА" ---
    jobs = prepare_universes(experiments, UNIVERSE_CACHE_DIR)
    
    # --- ФАЗА 2: "КОНВЕЙЕР" ---
    num_processes = 16 
    #num_processes = multiprocessing.cpu_count() # Максимум
    
    print(f"\n--- Phase 2: Running simulations on {num_processes} CPU cores ---")
    
    all_results = []
    start_time = time.time()
    
    with multiprocessing.Pool(processes=num_processes) as pool:
        results_iterator = pool.imap_unordered(run_simulation, jobs)
        
        for result in tqdm(results_iterator, total=len(jobs), desc="Running Simulations"):
            if result:
                all_results.append(result)
                
    end_time = time.time()
    print(f"\n{'='*50}\nAll experiments finished in {(end_time - start_time)/60:.2f} minutes.")
    
    if all_results:
        print(f"Saving {len(all_results)} results to '{RESULTS_FILE}'...")
        df = pd.DataFrame(sorted(all_results, key=lambda x: x['id']))
        df.to_excel(RESULTS_FILE, index=False, engine='openpyxl')
        print("Save complete.")
    else:
        print("No results to save.")