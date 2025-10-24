import numpy as np
import time
from rng import CryptoRNG 
import random

def generate_universe(master_key: str, size: int, local_k: int, rewire_p: float, reciprocity_f: float):
    """
    Генерирует вселенную с топологией "малого мира" и настраиваемой взаимностью.
    Теперь корректно работает с любым local_k от 0 до 8.
    """
    print(f"\n--- Generating a {size}x{size} universe ---")
    print(f"Master Key: '{master_key}'")
    print(f"Topology: Small-World (local_k={local_k}, rewire_p={rewire_p:.2%})")
    print(f"Reciprocity Factor: {reciprocity_f:.2%}")
    
    total_cells = size * size

    # Генерация начального состояния (без изменений)
    start_time = time.time()
    initial_state_1d = np.zeros(total_cells, dtype=np.uint8) 
    state_rng = CryptoRNG(seed=master_key, salt="initial_state")
    for i in range(total_cells):
        initial_state_1d[i] = state_rng.randint(0, 1)
    initial_state_2d = initial_state_1d.reshape((size, size))
    print(f"Generated initial state in {time.time() - start_time:.4f} seconds.")

    # Генерация "Паутины"
    start_time = time.time()
    
    rewire_rng = CryptoRNG(seed=master_key, salt="web_rewire")
    reciprocity_rng = CryptoRNG(seed=master_key, salt="web_reciprocity")
    
    web = [set() for _ in range(total_cells)]

    # --- ИСПРАВЛЕННЫЙ БЛОК ГЕНЕРАЦИИ ЛОКАЛЬНОЙ СЕТИ ---
    # 1. Определяем все 8 возможных смещений для соседства Мура
    moore_offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),          (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    # 2. Убеждаемся, что local_k не превышает максимальное число соседей
    k_to_connect = min(local_k, len(moore_offsets))
    
    # 3. Создаем регулярную локальную решетку
    for i in range(total_cells):
        y, x = divmod(i, size)
        
        # Берем только первые `k_to_connect` соседей из списка
        for dx, dy in moore_offsets[:k_to_connect]:
            nx, ny = (x + dx) % size, (y + dy) % size
            neighbor_idx = ny * size + nx
            web[i].add(neighbor_idx)
    # --- КОНЕЦ ИСПРАВЛЕННОГО БЛОКА ---

    # Шаг 2: Переподключение (создание "червоточин")
    if rewire_p > 0:
        for i in range(total_cells):
            for neighbor_idx in list(web[i]):
                if i > neighbor_idx: continue
                if rewire_rng.randint(1, 1000) <= rewire_p * 1000:
                    web[i].remove(neighbor_idx)
                    # Если связь была взаимной, рвем ее в обе стороны
                    if i in web[neighbor_idx]:
                        web[neighbor_idx].remove(i)
                    
                    while True:
                        new_neighbor_idx = rewire_rng.randint(0, total_cells - 1)
                        if new_neighbor_idx != i and new_neighbor_idx not in web[i]:
                            web[i].add(new_neighbor_idx)
                            break
    
    # Шаг 3: Установка взаимности
    final_web = [set(s) for s in web]
    for i in range(total_cells):
        for neighbor_idx in list(final_web[i]):
            if i not in final_web[neighbor_idx]:
                if reciprocity_rng.randint(1, 1000) <= reciprocity_f * 1000:
                    final_web[neighbor_idx].add(i)

    list_web = [list(s) for s in final_web]
    
    end_time = time.time()
    print(f"Generated web topology in {time.time() - start_time:.4f} seconds.")
    
    return initial_state_2d, list_web

# Блок if __name__ == "__main__": остается без изменений.
if __name__ == "__main__":
    state, web = generate_universe(
        master_key="TestRun_K5",
        size=128,
        local_k=5, # Теперь это будет работать
        rewire_p=0.1,
        reciprocity_f=0.8
    )
    print(f"\n--- Verification ---")
    print(f"Shape of the state grid: {state.shape}")
    print(f"Cell 0 has {len(web[0])} neighbors.")
    # Проверим, что соседи действительно создались
    assert len(web[0]) > 0, "Error: Neighbor generation failed!"
    print("Verification successful!")