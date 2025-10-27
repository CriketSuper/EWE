import numpy as np
import time
from rng import CryptoRNG 
import random

def generate_universe(
    master_key: str, 
    size: int, 
    local_k: int, 
    chaos_k: int, 
    chaos_probability: float, 
    reciprocity_f: float,
    is_clear: bool
):
    """
    Генерирует вселенную с раздельным контролем локальных и нелокальных связей.
    Версия 4.0: Реализована модель с `local_k`, `chaos_k` и `chaos_probability`.
    """
    print(f"\n--- Generating a {size}x{size} universe ---")
    print(f"Master Key: '{master_key}'")
    print(f"Local connections: {local_k}")
    print(f"Non-local potential: {chaos_k} connections with {chaos_probability:.2%} chance each")
    print(f"Reciprocity Factor: {reciprocity_f:.2%}")
    
    total_cells = size * size

    # Генерация начального состояния (без изменений)
    start_time = time.time()
    initial_state_1d = np.zeros(total_cells, dtype=np.uint8) 
    
    if is_clear:
        # Если флаг is_clear, мы оставляем массив нулевым.
        print("Generated a clear (empty) initial state.")
    else:
        # Иначе, запускаем случайную генерацию, как и раньше.
        state_rng = CryptoRNG(seed=master_key, salt="initial_state")
        for i in range(total_cells):
            initial_state_1d[i] = state_rng.randint(0, 1)
        print("Generated a random initial state.")

    initial_state_2d = initial_state_1d.reshape((size, size))
    print(f"Initial state generation took {time.time() - start_time:.4f} seconds.")

    # --- НОВАЯ ЛОГИКА ГЕНЕРАЦИИ ПАУТИНЫ ---
    start_time = time.time()
    web = [set() for _ in range(total_cells)]
    reciprocity_rng = CryptoRNG(seed=master_key, salt="web_reciprocity")
    
    # Определяем смещения для локальных соседей
    moore_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    von_neumann_offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    
    for i in range(total_cells):
        # Шаг 1: Добавляем детерминированные локальные связи
        if local_k > 0:
            y, x = divmod(i, size)
            offsets = von_neumann_offsets if local_k <= 4 else moore_offsets
            k_to_connect = min(local_k, len(offsets))
            
            for dx, dy in offsets[:k_to_connect]:
                nx, ny = (x + dx) % size, (y + dy) % size
                web[i].add(ny * size + nx)
        
        # Шаг 2: Добавляем вероятностные нелокальные связи
        if chaos_k > 0 and chaos_probability > 0:
            chaos_rng = CryptoRNG(seed=master_key, salt=f"chaos_connections_{i}")
            # Для каждой ячейки `chaos_k` раз "подбрасываем монетку"
            for _ in range(chaos_k):
                if chaos_rng.randint(1, 1000) <= chaos_probability * 1000:
                    # Если "монетка" выпала удачно, добавляем одну случайную связь
                    while True:
                        new_neighbor = chaos_rng.randint(0, total_cells - 1)
                        if new_neighbor != i and new_neighbor not in web[i]:
                            web[i].add(new_neighbor)
                            break
                            
    # Шаг 3: Применяем взаимность ко всем созданным связям
    final_web = [set(s) for s in web]
    for i in range(total_cells):
        for neighbor_idx in list(web[i]):
            if i not in final_web[neighbor_idx]:
                if reciprocity_rng.randint(1, 1000) <= reciprocity_f * 1000:
                    final_web[neighbor_idx].add(i)

    list_web = [list(s) for s in final_web]
    
    end_time = time.time()
    print(f"Generated web topology in {time.time() - start_time:.4f} seconds.")
    
    min_neighbors = min(len(s) for s in list_web) if total_cells > 0 and list_web else 0
    if total_cells > 0 and min_neighbors == 0:
        print("WARNING: Some cells have 0 outgoing neighbors!")
    elif total_cells > 0:
        avg_neighbors = sum(len(n) for n in list_web) / len(list_web)
        print(f"Avg neighbors per cell: {avg_neighbors:.2f} (Min: {min_neighbors})")
    
    return initial_state_2d, list_web

if __name__ == "__main__":
    # Тестовый запуск для проверки
    state, web = generate_universe(
        master_key="FinalTest",
        size=32,
        local_k=2,
        rewire_p=0.0,
        reciprocity_f=1.0
    )
    print(f"\n--- Verification ---")
    print(f"Shape of the state grid: {state.shape}")
    avg_neighbors = sum(len(n) for n in web) / len(web)
    print(f"Average neighbors per cell: {avg_neighbors:.2f}")

    state, web = generate_universe(
        master_key="FinalTest",
        size=32,
        local_k=8,
        rewire_p=0.1,
        reciprocity_f=0.8
    )
    avg_neighbors = sum(len(n) for n in web) / len(web)
    print(f"Average neighbors per cell (small-world): {avg_neighbors:.2f}")