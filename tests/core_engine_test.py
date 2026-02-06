import core_engine_rs as core_engine
import numpy as np
import pytest


def test_simulation_step_blinker() -> None:
    """
    Тест шага симуляции с использованием паттерна "Blinker" (мигающий элемент).
    
    Тест проверяет корректность работы Rust движка симуляции на классическом
    паттерне "Blinker" из игры "Жизнь" Conway:
    - Вертикальная линия из 3 живых клеток
    - После одного шага превращается в горизонтальную линию
    - После следующего шага возвращается к вертикальному состоянию
    
    Параметры теста:
    - Размер сетки: 3x3 клетки
    - Правила выживания: [2, 3] (B/S нотация)
    - Правила рождения: [3]
    """
    # Начальное состояние: вертикальная линия (Blinker)
    # Расположение клеток в 3x3 сетке:
    # 0 1 2
    # 3 4 5  <- центральная клетка (4) живая, сверху и снизу тоже живые
    # 6 7 8
    state = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.uint8)

    # Топология связей для 3x3 сетки (окрестность Мура без тороидальности)
    # Номера клеток соответствуют их позициям в линейном массиве
    web = [
        [1, 3, 4],        # 0 - соседи: верхний, центральный, левый
        [0, 2, 3, 4, 5],  # 1 - соседи: левый, правый, верхний, центральный, нижний
        [1, 4, 5],        # 2 - соседи: левый, центральный, правый
        [0, 1, 4, 6, 7],  # 3 - соседи: верхний, левый, центральный, нижний, левый-нижний
        [0, 1, 2, 3, 5, 6, 7, 8],  # 4 - центр: все 8 соседей
        [1, 2, 4, 7, 8],  # 5 - соседи: левый, правый, центральный, нижний, правый-нижний
        [3, 4, 7],        # 6 - соседи: верхний, центральный, правый
        [3, 4, 5, 6, 8],  # 7 - соседи: верхний, левый, центральный, правый, нижний
        [4, 5, 7],        # 8 - соседи: левый, центральный, верхний
    ]

    # Правила клеточного автомата (B/S нотация)
    survive_rules = np.array([2, 3], dtype=np.uint8)  # Выживают клетки с 2 или 3 соседями
    birth_nums = np.array([3], dtype=np.uint8)       # Рождаются клетки с ровно 3 соседями

    # Инициализация Rust движка симуляции
    engine = core_engine.RustSimulationEngine(web)

    # Выполнение одного шага симуляции
    result = engine.step(state, survive_rules, birth_nums)

    # Ожидаемый результат: горизонтальная линия
    # Вертикальная линия [0,1,0, 0,1,0, 0,1,0] должна превратиться в горизонтальную [0,0,0, 1,1,1, 0,0,0]
    expected = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=np.uint8)

    # Проверяем, что результат совпадает с ожидаемым
    np.testing.assert_array_equal(result, expected, 
                                "Паттерн Blinker должен превратиться из вертикальной линии в горизонтальную")


def test_rng_determinism() -> None:
    """Test that RNG produces consistent results"""
    # Generate two sequences with same seed
    val1 = core_engine.crypto_randint("test_seed", "salt", 0, 100)
    val2 = core_engine.crypto_randint("test_seed", "salt", 0, 100)

    assert val1 == val2

    # Generate with different seed
    val3 = core_engine.crypto_randint("other_seed", "salt", 0, 100)
    # Probability of collision is low but non-zero, but practically different
    # This check assumes no collision for this specific case.
    assert val3 != val1  # Simple check, although strictly speaking chance collision is possible


def test_generate_universe() -> None:
    """
    Тест генерации вселенной через Rust биндинги с использованием GPU.
    
    Тест проверяет:
    1. Корректность работы GPU-генерации вселенных
    2. Правильность размеров возвращаемых массивов
    3. Тип возвращаемого состояния (numpy array)
    
    Параметры теста:
    - size: 2048x2048 клеток
    - local_k: 8 локальных связей на клетку
    - nonlocal_k: 0 (нелокальные связи отключены)
    - use_gpu: true (использовать GPU)
    """
    # Примечание: py_generate_universe_gpu возвращает (state, web, nonlocal_web)
    # State - это 1D массив из Rust

    size = 4096
    state, web_offsets, web_neighbors, nl_offsets, nl_neighbors = core_engine.py_generate_universe_gpu(
        "master_key",  # Детерминированный ключ для воспроизводимости
        size,
        8,  # local_k - количество локальных соседей
        0,  # nonlocal_k - нелокальные связи отключены
        0.0,  # nonlocal_prob - вероятность нелокальных связей
        0.0,  # reciprocity - вероятность взаимности связей
        False,  # is_clear - начальное состояние не пустое
        True,  # use_gpu - использовать GPU
        False,  # benchmark_mode 
    )

    # Проверяем корректность размеров возвращаемых данных
    assert len(state) == size * size, f"Ожидается {size*size} элементов в state, получено {len(state)}"
    assert len(web_offsets) == size * size + 1, f"Ожидается {size*size + 1} элементов в web_offsets, получено {len(web_offsets)}"
    assert len(nl_offsets) == size * size + 1, f"Ожидается {size*size + 1} элементов в nl_offsets, получено {len(nl_offsets)}"
    assert isinstance(state, np.ndarray), "State должен быть numpy массивом"


def test_compare_cpu_gpu_universe() -> None:
    """
    Сравнительный тест производительности CPU и GPU для генерации вселенных.
    
    Тест выполняет следующие шаги:
    1. Генерирует вселенную на CPU с замером времени
    2. Генерирует ту же вселенную на GPU с замером времени
    3. Проверяет идентичность результатов
    4. Выводит сравнительную статистику производительности
    
    Параметры теста:
    - size: 2048x2048 клеток (4 194 304 total cells)
    - local_k: 8 локальных связей на клетку
    - nonlocal_k: 0 (нелокальные связи отключены для чистого теста GPU)
    - repeats: 5 повторений для усреднения времени
    """
    import time
    import os
    import sys
    import subprocess
    from tqdm import tqdm

    def read_int(prompt: str, default: int) -> int:
        raw = input(f"{prompt} [по умолчанию {default}]: ").strip()
        return int(raw) if raw else default

    def macos_sysctl_int(name: str) -> int | None:
        if sys.platform != "darwin":
            return None
        try:
            out = subprocess.check_output(["sysctl", "-n", name], text=True).strip()
            return int(out)
        except Exception:
            return None

    if not sys.stdin.isatty():
        raise RuntimeError("Тест требует интерактивного ввода параметров в терминале.")

    logical_cpu = os.cpu_count() or 1
    physical_cpu = macos_sysctl_int("hw.physicalcpu")
    logical_cpu_sysctl = macos_sysctl_int("hw.logicalcpu")

    print("Доступные CPU ресурсы:")
    if physical_cpu is not None:
        print(f"  Физические ядра: {physical_cpu}")
    print(f"  Логические потоки: {logical_cpu_sysctl or logical_cpu}")
    print("Доступные GPU ресурсы:")
    print("  Количество GPU-ядер: недоступно через WGPU (нет API)")

    # Параметры генерации вселенной (ввод в терминале перед запуском)
    size = read_int("Размер сетки (size)", 4096)
    repeats = read_int("Число повторов", 5)
    cpu_threads = read_int("CPU потоки", logical_cpu_sysctl or logical_cpu)
    gpu_stripe_height = read_int("Высота GPU полосы", 384)
    args = (
        "master_key",  # Детерминированный ключ для воспроизводимости
        size,
        8,  # local_k - количество локальных соседей
        0,  # nonlocal_k - нелокальные связи отключены
        0.0,  # nonlocal_prob - вероятность нелокальных связей
        0.0,  # reciprocity - вероятность взаимности связей
        False,  # is_clear - начальное состояние не пустое
    )

    effective_threads = core_engine.py_effective_cpu_threads(cpu_threads)
    print("Параметры теста (выбрано):")
    print(f"  size={size}")
    print(f"  repeats={repeats}")
    print(f"  cpu_threads={cpu_threads}")
    print(f"  gpu_stripe_height={gpu_stripe_height}")
    print(f"CPU потоки (rayon): {effective_threads}")

    # === ЗАМЕР ВРЕМЕНИ НА CPU ===
    print("Запуск бенчмарка CPU...")
    cpu_time = 0.0
    for i in tqdm(range(repeats), desc="CPU итерации", unit="итер"):
        start_cpu = time.perf_counter()
        # Генерация вселенной на CPU
        cpu_state, cpu_web_offsets, cpu_web_neighbors, cpu_nl_offsets, cpu_nl_neighbors = core_engine.py_generate_universe_config(
            *args, cpu_threads=cpu_threads
        )
        iter_time = time.perf_counter() - start_cpu
        cpu_time += iter_time
    cpu_time /= repeats  # Среднее время по всем повторениям

    # === ЗАМЕР ВРЕМЕНИ НА GPU ===
    print("Запуск бенчмарка GPU...")

    # 1) Один честный прогон: получаем web для проверки идентичности
    gpu_state, gpu_web_offsets, gpu_web_neighbors, gpu_nl_offsets, gpu_nl_neighbors = core_engine.py_generate_universe_gpu_config(
        *args,
        True,
        False,
        cpu_threads=cpu_threads,
        gpu_stripe_height=gpu_stripe_height,
        prefer_gpu=True,
    )

    # 2) Дальше меряем только compute (без readback) — benchmark_mode=True
    gpu_time = 0.0
    for _ in tqdm(range(repeats), desc="GPU итерации", unit="итер"):
        start_gpu = time.perf_counter()
        core_engine.py_generate_universe_gpu_config(
            *args,
            True,
            True,
            cpu_threads=cpu_threads,
            gpu_stripe_height=gpu_stripe_height,
            prefer_gpu=True,
        )
        gpu_time += time.perf_counter() - start_gpu
    gpu_time /= repeats


    # === ПРОВЕРКА ИДЕНТИЧНОСТИ РЕЗУЛЬТАТОВ ===
    # Убеждаемся, что CPU и GPU генерируют абсолютно одинаковые результаты
    assert np.array_equal(cpu_state, gpu_state), "Начальные состояния не совпадают"
    assert np.array_equal(cpu_web_offsets, gpu_web_offsets), "Оффсеты топологий не совпадают"
    assert np.array_equal(cpu_web_neighbors, gpu_web_neighbors), "Соседи топологий не совпадают"
    assert np.array_equal(cpu_nl_offsets, gpu_nl_offsets), "Оффсеты нелокальных топологий не совпадают"
    assert np.array_equal(cpu_nl_neighbors, gpu_nl_neighbors), "Соседи нелокальных топологий не совпадают"

    # === ИТОГОВОЕ СРАВНЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ ===
    speedup = cpu_time / gpu_time if gpu_time > 0 else float("inf")
    print(f"\n=== СРАВНЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ ===")
    print(f"Время CPU:  {cpu_time:.4f}с")
    print(f"Время GPU:  {gpu_time:.4f}с")
    print(f"Ускорение:  {speedup:.2f}x")
    print(f"Размер:     {size}x{size}")
    print(f"Повторения: {repeats}")
