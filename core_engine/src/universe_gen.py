import numpy as np
import time
from core_engine.src.rng import CryptoRNG 

def generate_universe(
    master_key: str, 
    size: int, 
    local_k: int, 
    nonlocal_k: int, 
    nonlocal_prob: float, 
    reciprocity_f: float,
    is_clear: bool
):
    """
    Генерирует вселенную, разделяя локальные и нелокальные связи.
    Возвращает initial_state, объединенную 'паутину' и 'паутину' только из нелокальных связей.
    """
    
    # --- Блок вывода информации в консоль ---
    print(f"\n--- Generating a {size}x{size} universe ---")
    print(f"Master Key: '{master_key}'")
    
    total_cells = size * size

    # --- Генерация начального состояния ---
    start_time = time.time()
    initial_state_1d = np.zeros(total_cells, dtype=np.uint8) 
    
    if is_clear:
        print("Generated a clear (empty) initial state.")
    else:
        state_rng = CryptoRNG(seed=master_key, salt="initial_state")
        
        for i in range(total_cells):
            initial_state_1d[i] = state_rng.randint(0, 1)
            
        print("Generated a random initial state.")

    initial_state_2d = initial_state_1d.reshape((size, size))
    print(f"Initial state generation took {time.time() - start_time:.4f} seconds.")

    # --- Генерация "Паутины" ---
    print(f"Topology: Local-k={local_k}, Chaos-k={nonlocal_k}, Chaos-p={nonlocal_prob:.2%}")
    print(f"Reciprocity Factor: {reciprocity_f:.2%}")
    start_time = time.time()
    
    # Создаем три отдельных структуры для связей
    local_web = [set() for _ in range(total_cells)]
    non_local_web = [set() for _ in range(total_cells)]
    
    # Определяем смещения для локальных соседей
    moore_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    von_neumann_offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    
    for i in range(total_cells):
        y, x = divmod(i, size)
        
        # Шаг 1: Добавляем детерминированные локальные связи в local_web
        if local_k > 0:
            offsets = von_neumann_offsets if local_k <= 4 else moore_offsets
            k_to_connect = min(local_k, len(offsets))
            
            for dx, dy in offsets[:k_to_connect]:
                nx, ny = (x + dx) % size, (y + dy) % size
                local_web[i].add(ny * size + nx)
        
        # Шаг 2: Добавляем вероятностные нелокальные связи в non_local_web
        if nonlocal_k > 0 and nonlocal_prob > 0:
            
            chaos_rng = CryptoRNG(seed=master_key, salt=f"chaos_connections_{i}")
            
            for _ in range(nonlocal_k):
                
                if chaos_rng.randint(1, 1000) <= nonlocal_prob * 1000:
                    
                    while True:
                        new_neighbor = chaos_rng.randint(0, total_cells - 1)
                        
                        # Проверяем, что новый сосед не является прямым локальным соседом
                        y_new, x_new = divmod(new_neighbor, size)
                        dist_x = min(abs(x - x_new), size - abs(x - x_new))
                        dist_y = min(abs(y - y_new), size - abs(y - y_new))
                        
                        if max(dist_x, dist_y) > 1 and new_neighbor != i:
                            non_local_web[i].add(new_neighbor)
                            break

    # Шаг 3: Объединяем сети и применяем взаимность
    web = [local_web[i].union(non_local_web[i]) for i in range(total_cells)]
    
    reciprocity_rng = CryptoRNG(seed=master_key, salt="web_reciprocity")
    for i in range(total_cells):
        
        for neighbor_idx in list(web[i]):
            
            # Проверяем, существует ли уже обратная связь
            if i not in web[neighbor_idx]:
                
                # Если нет, "подбрасываем монетку", чтобы ее создать
                if reciprocity_rng.randint(1, 1000) <= reciprocity_f * 1000:
                    web[neighbor_idx].add(i)

    # Конвертируем все в финальные списки
    final_web = [list(s) for s in web]
    final_non_local_web = [list(s) for s in non_local_web]
    
    end_time = time.time()
    print(f"Generated web topology in {end_time - start_time:.4f} seconds.")
    
    # Вывод статистики
    avg_neighbors = sum(len(n) for n in final_web) / total_cells if total_cells > 0 else 0
    non_local_count = sum(1 for s in final_non_local_web if s)
    print(f"Avg neighbors per cell: {avg_neighbors:.2f}")
    print(f"Cells with non-local links: {non_local_count}")
    
    # Возвращаем ТРИ элемента: состояние, полная "паутина", "паутина" только из нелокальных связей
    return initial_state_2d, final_web, final_non_local_web


# Блок для самостоятельного тестирования файла
if __name__ == "__main__":
    print("--- Running standalone test for universe_gen.py ---")
    
    state, web, non_local_web = generate_universe(
        master_key="StandaloneTest",
        size=32,
        local_k=8,
        nonlocal_k=5,
        nonlocal_prob=0.2,
        reciprocity_f=0.5,
        is_clear=False
    )
    
    print("\n--- Verification ---")
    print(f"State shape: {state.shape}")
    print(f"Total links in main web for cell 0: {len(web[0])}")
    print(f"Non-local links for cell 0: {non_local_web[0]}")

    # Найдем первую ячейку с нелокальными связями для проверки
    first_nl_cell = -1
    for i, nl_neighbors in enumerate(non_local_web):
        
        if nl_neighbors:
            first_nl_cell = i
            break
    
    if first_nl_cell != -1:
        print(f"\nExample check for cell {first_nl_cell}:")
        print(f"  All its neighbors: {web[first_nl_cell]}")
        print(f"  Of which, non-local are: {non_local_web[first_nl_cell]}")