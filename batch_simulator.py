import numpy as np
from numba.typed import List
import hashlib
import collections
import yaml
import pandas as pd
import time
import zlib
import statistics
import multiprocessing # <--- НОВЫЙ ИМПОРТ
from tqdm import tqdm   # <--- НОВЫЙ ИМПОРТ (для прогресс-бара)
import itertools

from universe_gen import generate_universe
from simulator_core import simulation_step

# Эта функция почти не изменилась. Главное - она теперь ВОЗВРАЩАЕТ результат, а не пишет в файл.
def run_simulation(config: dict):
    # --- Извлечение параметров ---
    exp_id = config['id']
    key = config['key']
    grid_size = config['grid_size']
    local_k = config.get('local_k', 8)
    # --- НОВЫЕ ПАРАМЕТРЫ ИЗ ВАШЕЙ ВЕРСИИ КОДА ---
    chaos_k = config.get('chaos_k', 0)
    chaos_probability = config.get('chaos_probability', 0.0)
    reciprocity_f = config.get('reciprocity_f', 1.0)
    
    # --- НОВЫЙ ГИБКИЙ ПАРСИНГ ПРАВИЛ ---
    birth_nums = tuple(config.get('birth_nums', []))

    if 'survive_nums' in config:
        survive_rules = tuple(config['survive_nums'])
        survive_rules_str = f"S{str(config['survive_nums'])}"
    elif 'survive_min' in config and 'survive_max' in config:
        survive_rules = (config['survive_min'], config['survive_max'])
        survive_rules_str = f"S{config['survive_min']}-{config['survive_max']}"
    else: # Правила по умолчанию, если не указаны
        survive_rules = (2, 3) 
        survive_rules_str = "S2-3"

    # --- Настройки симуляции ---
    MAX_ITERATIONS = 100000
    MAX_HISTORY_SIZE = 100000 # Увеличено, как вы хотели
    METRICS_INTERVAL = 100
    
    # Убираем лишние print'ы, чтобы лог был чище
    
    current_state, web_topology = generate_universe(
        master_key=key, size=grid_size, local_k=local_k, 
        chaos_k=chaos_k, chaos_probability=chaos_probability, 
        reciprocity_f=reciprocity_f
    )
    
    web_typed = List()
    for sublist in web_topology:
        web_typed.append(List(sublist))

    history = collections.OrderedDict()
    metrics_log = []
    
    final_status = "Chaotic"
    final_iteration = MAX_ITERATIONS
    cycle_length = 0

    for iteration in range(MAX_ITERATIONS):
        if np.sum(current_state) == 0:
            final_status, final_iteration = "Died", iteration
            break

        state_1d = current_state.flatten()
        state_bytes = state_1d.tobytes()
        state_hash = hashlib.sha1(state_bytes).hexdigest()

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
            
        next_state_1d = simulation_step(state_1d, web_typed, survive_rules, birth_nums)

        if iteration % METRICS_INTERVAL == 0:
            total_cells = grid_size * grid_size
            density = np.sum(next_state_1d) / total_cells
            delta = np.sum(state_1d != next_state_1d) / total_cells
            compression = len(zlib.compress(next_state_1d.tobytes())) / total_cells
            metrics_log.append({"density": density, "delta": delta, "compression": compression})

        current_state = next_state_1d.reshape((grid_size, grid_size))

    avg_density = statistics.mean([m['density'] for m in metrics_log]) if metrics_log else 0
    avg_delta = statistics.mean([m['delta'] for m in metrics_log]) if metrics_log else 0
    avg_compression = statistics.mean([m['compression'] for m in metrics_log]) if metrics_log else 0

    # --- ГЛАВНОЕ ИЗМЕНЕНИЕ: Возвращаем результат как словарь ---
    return {
        "id": exp_id, "key": key, "grid_size": grid_size,
        "local_k": local_k, "chaos_k": chaos_k, "chaos_probability": chaos_probability,
        "reciprocity_f": reciprocity_f,
        "birth_nums": str(birth_nums), "survive_rules": survive_rules_str,
        "final_status": final_status, "end_iteration": final_iteration,
        "cycle_length": cycle_length, "avg_density": f"{avg_density:.4f}",
        "avg_delta": f"{avg_delta:.4f}", "avg_compression": f"{avg_compression:.4f}"
    }

# --- ГЛАВНОЕ ИЗМЕНЕНИЕ: Основной блок теперь управляет параллельными процессами ---
if __name__ == "__main__":
    
    # Этот "стражник" `if __name__ == "__main__":` ОБЯЗАТЕЛЕН для multiprocessing в Windows.
    # Он не дает дочерним процессам заново импортировать и выполнять этот код, создавая бесконечный цикл.
    
    CONFIG_FILE = 'experiments2.yaml'
    RESULTS_FILE = 'full_results.xlsx'
    
    print(f"Loading experiments from {CONFIG_FILE}...")
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    experiments = config_data.get('experiments', [])
    
    experiments = []
    if 'experiment_groups' in config_data:
        # itertools.chain.from_iterable "расплющивает" список списков в один
        experiments = list(itertools.chain.from_iterable(config_data['experiment_groups'].values()))
    
    print(f"Found {len(experiments)} experiments to run.")
    
    # Определяем, сколько ядер использовать. Можно поставить конкретное число.
    num_processes = multiprocessing.cpu_count()
    print(f"Starting experiments on {num_processes} CPU cores...")
    
    all_results = []
    start_time = time.time()
    
    # --- НОВЫЙ БЛОК: Параллельный запуск ---
    # `with Pool(...)` гарантирует, что все процессы будут корректно завершены
    with multiprocessing.Pool(processes=num_processes) as pool:
        # `pool.imap_unordered` - эффективный способ обработки результатов по мере их поступления
        # `tqdm` обертка создает красивый прогресс-бар
        results_iterator = pool.imap_unordered(run_simulation, experiments)
        
        for result in tqdm(results_iterator, total=len(experiments), desc="Running Experiments"):
            if result:
                all_results.append(result)
    # --- КОНЕЦ НОВОГО БЛОКА ---
                
    end_time = time.time()
    print(f"\n{'='*50}\nAll experiments finished in {(end_time - start_time)/60:.2f} minutes.")
    
    if all_results:
        print(f"Saving {len(all_results)} results to '{RESULTS_FILE}'...")
        # Сортируем результаты по ID для удобства
        df = pd.DataFrame(sorted(all_results, key=lambda x: x['id']))
        df.to_excel(RESULTS_FILE, index=False, engine='openpyxl')
        print("Save complete.")
    else:
        print("No results to save.")