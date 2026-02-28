import os
import time

import core_engine_rs as core_engine
import numpy as np
import pytest

RUN_GPU_TESTS = os.environ.get("EWE_RUN_GPU_TESTS", "0") == "1"
RUN_BENCHMARK_TESTS = os.environ.get("EWE_RUN_BENCHMARK_TESTS", "0") == "1"
RUN_SINGLE_THREAD_BENCH = os.environ.get("EWE_RUN_SINGLE_THREAD_BENCH", "0") == "1"


def _blinker_case() -> tuple[np.ndarray, list[list[int]], np.ndarray, np.ndarray, np.ndarray]:
    # 3x3 blinker in vertical orientation.
    state = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.uint8)
    web = [
        [1, 3, 4],
        [0, 2, 3, 4, 5],
        [1, 4, 5],
        [0, 1, 4, 6, 7],
        [0, 1, 2, 3, 5, 6, 7, 8],
        [1, 2, 4, 7, 8],
        [3, 4, 7],
        [3, 4, 5, 6, 8],
        [4, 5, 7],
    ]
    survive_rules = np.array([2, 3], dtype=np.uint8)
    birth_nums = np.array([3], dtype=np.uint8)
    expected = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=np.uint8)
    return state, web, survive_rules, birth_nums, expected


def _local_topology_csr(size: int, cpu_threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    # Local Moore neighborhood only (k=8), no non-local edges.
    _state, web_offsets, web_neighbors, _nl_offsets, _nl_neighbors = core_engine.py_generate_universe_config(
        "topology_key",
        size,
        8,
        0,
        0.0,
        0.0,
        True,
        cpu_threads=cpu_threads,
    )
    return web_offsets, web_neighbors


def test_simulation_step_blinker() -> None:
    state, web, survive_rules, birth_nums, expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)
    result = engine.step(state, survive_rules, birth_nums)
    np.testing.assert_array_equal(result, expected)


def test_simulation_step_blinker_rayon() -> None:
    state, web, survive_rules, birth_nums, expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)
    result = engine.step_cpu(state, survive_rules, birth_nums, cpu_threads=4)
    np.testing.assert_array_equal(result, expected)


def test_simulation_step_blinker_gpu() -> None:
    if not RUN_GPU_TESTS:
        pytest.skip("GPU tests are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    state, web, survive_rules, birth_nums, expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)
    result = engine.step_gpu(state, survive_rules, birth_nums, gpu_chunk_height=128, verbose=False)
    np.testing.assert_array_equal(result, expected)


def test_simulation_step_blinker_auto() -> None:
    if not RUN_GPU_TESTS:
        pytest.skip("GPU tests are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    state, web, survive_rules, birth_nums, expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)
    result = engine.step_auto(
        state,
        survive_rules,
        birth_nums,
        cpu_threads=4,
        gpu_chunk_height=128,
        prefer_gpu=True,
        verbose=False,
    )
    np.testing.assert_array_equal(result, expected)


def test_simulation_step_blinker_cpu_gpu_consistency() -> None:
    if not RUN_GPU_TESTS:
        pytest.skip("GPU tests are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    state, web, survive_rules, birth_nums, _expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)

    out_cpu = engine.step(state, survive_rules, birth_nums)
    out_rayon = engine.step_cpu(state, survive_rules, birth_nums, cpu_threads=4)
    out_gpu = engine.step_gpu(state, survive_rules, birth_nums, gpu_chunk_height=128, verbose=False)

    np.testing.assert_array_equal(out_cpu, out_rayon)
    np.testing.assert_array_equal(out_cpu, out_gpu)
    print("CPU/Rayon/GPU results are equal (Blinker).")


def test_simulation_run_steps_metrics() -> None:
    state, web, survive_rules, birth_nums, _expected = _blinker_case()
    engine = core_engine.RustSimulationEngine(web)

    elapsed, avg_active, min_active, max_active, avg_changes = engine.run_steps_metrics(
        state,
        survive_rules,
        birth_nums,
        steps=10,
        backend="cpu",
        cpu_threads=4,
        gpu_chunk_height=128,
        prefer_gpu=True,
    )

    assert elapsed >= 0.0
    assert 0.0 <= avg_active <= 1.0
    assert 0.0 <= min_active <= 1.0
    assert 0.0 <= max_active <= 1.0
    assert 0.0 <= avg_changes <= 1.0
    print(
        "Metrics: "
        f"time={elapsed:.6f}s, "
        f"avg_active={avg_active:.6f}, "
        f"min_active={min_active:.6f}, "
        f"max_active={max_active:.6f}, "
        f"avg_changes={avg_changes:.6f}"
    )


def test_simulation_step_performance_compare() -> None:
    if not RUN_BENCHMARK_TESTS:
        pytest.skip("Benchmark tests are disabled. Set EWE_RUN_BENCHMARK_TESTS=1 to enable.")
    if not RUN_GPU_TESTS:
        pytest.skip("GPU benchmarks are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    size = int(os.environ.get("EWE_PERF_SIZE", "2048"))
    cpu_threads = int(os.environ.get("EWE_PERF_CPU_THREADS", "8"))
    gpu_chunk_height = int(os.environ.get("EWE_PERF_GPU_CHUNK", "512"))
    state = np.random.randint(0, 2, size=size * size, dtype=np.uint8)

    web_offsets, web_neighbors = _local_topology_csr(size, cpu_threads=cpu_threads)
    engine = core_engine.RustSimulationEngine.from_csr(web_offsets, web_neighbors, size)

    survive_rules = np.array([2, 3], dtype=np.uint8)
    birth_nums = np.array([3], dtype=np.uint8)

    cpu1: float | None = None
    if RUN_SINGLE_THREAD_BENCH:
        start = time.perf_counter()
        _ = engine.step_cpu(state, survive_rules, birth_nums, cpu_threads=1)
        cpu1 = time.perf_counter() - start

    start = time.perf_counter()
    _ = engine.step_cpu(state, survive_rules, birth_nums, cpu_threads=cpu_threads)
    cpu_par = time.perf_counter() - start

    start = time.perf_counter()
    _ = engine.step_gpu(
        state,
        survive_rules,
        birth_nums,
        gpu_chunk_height=gpu_chunk_height,
        verbose=False,
    )
    gpu = time.perf_counter() - start

    if cpu1 is not None:
        print(f"Single-step compare: CPU(1)={cpu1:.6f}s, CPU({cpu_threads})={cpu_par:.6f}s, GPU={gpu:.6f}s")
    else:
        print(f"Single-step compare: CPU(1)=skipped, CPU({cpu_threads})={cpu_par:.6f}s, GPU={gpu:.6f}s")


def test_simulation_multi_step_performance_compare() -> None:
    if not RUN_BENCHMARK_TESTS:
        pytest.skip("Benchmark tests are disabled. Set EWE_RUN_BENCHMARK_TESTS=1 to enable.")
    if not RUN_GPU_TESTS:
        pytest.skip("GPU benchmarks are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    size = int(os.environ.get("EWE_MULTI_PERF_SIZE", "2048"))
    steps = int(os.environ.get("EWE_MULTI_PERF_STEPS", "256"))
    repeats = int(os.environ.get("EWE_MULTI_PERF_REPEATS", "3"))
    cpu_threads = int(os.environ.get("EWE_MULTI_PERF_CPU_THREADS", str(os.cpu_count() or 1)))
    gpu_chunk_height = int(os.environ.get("EWE_MULTI_PERF_GPU_CHUNK", "512"))

    state = np.random.randint(0, 2, size=size * size, dtype=np.uint8)
    web_offsets, web_neighbors = _local_topology_csr(size, cpu_threads=cpu_threads)
    engine = core_engine.RustSimulationEngine.from_csr(web_offsets, web_neighbors, size)

    survive_rules = np.array([2, 3], dtype=np.uint8)
    birth_nums = np.array([3], dtype=np.uint8)

    cpu1_state: np.ndarray | None = None
    cpu1_elapsed: float | None = None
    if RUN_SINGLE_THREAD_BENCH:
        cpu1_state, cpu1_elapsed = engine.run_steps_benchmark(
            state,
            survive_rules,
            birth_nums,
            steps=steps,
            backend="cpu",
            cpu_threads=1,
            gpu_chunk_height=gpu_chunk_height,
            prefer_gpu=False,
            verbose=False,
        )
    cpu_rayon_state, cpu_rayon_elapsed = engine.run_steps_benchmark(
        state,
        survive_rules,
        birth_nums,
        steps=steps,
        backend="cpu",
        cpu_threads=cpu_threads,
        gpu_chunk_height=gpu_chunk_height,
        prefer_gpu=False,
        verbose=False,
    )
    gpu_state, gpu_elapsed = engine.run_steps_benchmark(
        state,
        survive_rules,
        birth_nums,
        steps=steps,
        backend="gpu",
        cpu_threads=cpu_threads,
        gpu_chunk_height=gpu_chunk_height,
        prefer_gpu=True,
        verbose=False,
    )
    if cpu1_state is not None:
        np.testing.assert_array_equal(cpu1_state, cpu_rayon_state)
        np.testing.assert_array_equal(cpu1_state, gpu_state)
    else:
        np.testing.assert_array_equal(cpu_rayon_state, gpu_state)

    cpu1_times: list[float] = [cpu1_elapsed] if cpu1_elapsed is not None else []
    cpu_rayon_times: list[float] = [cpu_rayon_elapsed]
    gpu_times: list[float] = [gpu_elapsed]
    for _ in range(max(0, repeats - 1)):
        if RUN_SINGLE_THREAD_BENCH:
            _cpu1_state, t_cpu1 = engine.run_steps_benchmark(
                state,
                survive_rules,
                birth_nums,
                steps=steps,
                backend="cpu",
                cpu_threads=1,
                gpu_chunk_height=gpu_chunk_height,
                prefer_gpu=False,
                verbose=False,
            )
        _cpu_rayon_state, t_cpu_rayon = engine.run_steps_benchmark(
            state,
            survive_rules,
            birth_nums,
            steps=steps,
            backend="cpu",
            cpu_threads=cpu_threads,
            gpu_chunk_height=gpu_chunk_height,
            prefer_gpu=False,
            verbose=False,
        )
        _gpu_state, t_gpu = engine.run_steps_benchmark(
            state,
            survive_rules,
            birth_nums,
            steps=steps,
            backend="gpu",
            cpu_threads=cpu_threads,
            gpu_chunk_height=gpu_chunk_height,
            prefer_gpu=True,
            verbose=False,
        )
        if cpu1_state is not None:
            np.testing.assert_array_equal(cpu1_state, _cpu1_state)
            np.testing.assert_array_equal(cpu1_state, _cpu_rayon_state)
            np.testing.assert_array_equal(cpu1_state, _gpu_state)
            cpu1_times.append(t_cpu1)
        else:
            np.testing.assert_array_equal(cpu_rayon_state, _cpu_rayon_state)
            np.testing.assert_array_equal(cpu_rayon_state, _gpu_state)
        cpu_rayon_times.append(t_cpu_rayon)
        gpu_times.append(t_gpu)

    avg_cpu_rayon = float(np.mean(cpu_rayon_times))
    avg_gpu = float(np.mean(gpu_times))
    gpu_vs_rayon = avg_cpu_rayon / avg_gpu if avg_gpu > 0 else float("inf")
    if cpu1_times:
        avg_cpu1 = float(np.mean(cpu1_times))
        rayon_speedup = avg_cpu1 / avg_cpu_rayon if avg_cpu_rayon > 0 else float("inf")
        gpu_vs_cpu1 = avg_cpu1 / avg_gpu if avg_gpu > 0 else float("inf")
    else:
        avg_cpu1 = None
        rayon_speedup = None
        gpu_vs_cpu1 = None

    if avg_cpu1 is not None and rayon_speedup is not None and gpu_vs_cpu1 is not None:
        print(
            "Multi-step benchmark: "
            f"size={size}, steps={steps}, repeats={repeats}, "
            f"CPU(1)={avg_cpu1:.6f}s, CPU({cpu_threads})={avg_cpu_rayon:.6f}s, GPU={avg_gpu:.6f}s, "
            f"Rayon speedup={rayon_speedup:.2f}x, GPU/CPU(1)={gpu_vs_cpu1:.2f}x, GPU/CPU({cpu_threads})={gpu_vs_rayon:.2f}x"
        )
    else:
        print(
            "Multi-step benchmark: "
            f"size={size}, steps={steps}, repeats={repeats}, "
            f"CPU(1)=skipped, CPU({cpu_threads})={avg_cpu_rayon:.6f}s, GPU={avg_gpu:.6f}s, "
            f"GPU/CPU({cpu_threads})={gpu_vs_rayon:.2f}x"
        )


def test_rng_determinism() -> None:
    val1 = core_engine.crypto_randint("test_seed", "salt", 0, 100)
    val2 = core_engine.crypto_randint("test_seed", "salt", 0, 100)
    assert val1 == val2

    val3 = core_engine.crypto_randint("other_seed", "salt", 0, 100)
    assert val3 != val1


def test_generate_universe() -> None:
    if not RUN_GPU_TESTS:
        pytest.skip("GPU tests are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    size = int(os.environ.get("EWE_UNIVERSE_TEST_SIZE", "2048"))
    state, web_offsets, web_neighbors, nl_offsets, nl_neighbors = core_engine.py_generate_universe_gpu(
        "master_key",
        size,
        8,
        0,
        0.0,
        0.0,
        False,
        True,
        False,
    )

    assert len(state) == size * size
    assert len(web_offsets) == size * size + 1
    assert len(nl_offsets) == size * size + 1
    assert isinstance(state, np.ndarray)
    assert isinstance(web_neighbors, np.ndarray)
    assert isinstance(nl_neighbors, np.ndarray)


def test_compare_cpu_gpu_universe() -> None:
    if not RUN_BENCHMARK_TESTS:
        pytest.skip("Benchmark tests are disabled. Set EWE_RUN_BENCHMARK_TESTS=1 to enable.")
    if not RUN_GPU_TESTS:
        pytest.skip("GPU benchmarks are disabled. Set EWE_RUN_GPU_TESTS=1 to enable.")

    verify_size = int(os.environ.get("EWE_UNIVERSE_VERIFY_SIZE", "1024"))
    bench_size = int(os.environ.get("EWE_UNIVERSE_BENCH_SIZE", "2048"))
    repeats = int(os.environ.get("EWE_UNIVERSE_BENCH_REPEATS", "3"))
    cpu_threads = int(os.environ.get("EWE_UNIVERSE_CPU_THREADS", str(os.cpu_count() or 1)))
    gpu_stripe_height = int(os.environ.get("EWE_UNIVERSE_GPU_STRIPE", "384"))

    verify_args = ("master_key", verify_size, 8, 0, 0.0, 0.0, False)
    cpu1_state: np.ndarray | None = None
    cpu1_web_offsets: np.ndarray | None = None
    cpu1_web_neighbors: np.ndarray | None = None
    cpu1_nl_offsets: np.ndarray | None = None
    cpu1_nl_neighbors: np.ndarray | None = None
    if RUN_SINGLE_THREAD_BENCH:
        cpu1_state, cpu1_web_offsets, cpu1_web_neighbors, cpu1_nl_offsets, cpu1_nl_neighbors = (
            core_engine.py_generate_universe_config(*verify_args, cpu_threads=1)
        )
    cpu_state, cpu_web_offsets, cpu_web_neighbors, cpu_nl_offsets, cpu_nl_neighbors = (
        core_engine.py_generate_universe_config(*verify_args, cpu_threads=cpu_threads)
    )
    gpu_state, gpu_web_offsets, gpu_web_neighbors, gpu_nl_offsets, gpu_nl_neighbors = (
        core_engine.py_generate_universe_gpu_config(
            *verify_args,
            True,
            False,
            cpu_threads=cpu_threads,
            gpu_stripe_height=gpu_stripe_height,
            prefer_gpu=True,
        )
    )

    if cpu1_state is not None:
        assert np.array_equal(cpu1_state, cpu_state)
        assert np.array_equal(cpu1_web_offsets, cpu_web_offsets)
        assert np.array_equal(cpu1_web_neighbors, cpu_web_neighbors)
        assert np.array_equal(cpu1_nl_offsets, cpu_nl_offsets)
        assert np.array_equal(cpu1_nl_neighbors, cpu_nl_neighbors)

        assert np.array_equal(cpu1_state, gpu_state)
        assert np.array_equal(cpu1_web_offsets, gpu_web_offsets)
        assert np.array_equal(cpu1_web_neighbors, gpu_web_neighbors)
        assert np.array_equal(cpu1_nl_offsets, gpu_nl_offsets)
        assert np.array_equal(cpu1_nl_neighbors, gpu_nl_neighbors)
    else:
        assert np.array_equal(cpu_state, gpu_state)
        assert np.array_equal(cpu_web_offsets, gpu_web_offsets)
        assert np.array_equal(cpu_web_neighbors, gpu_web_neighbors)
        assert np.array_equal(cpu_nl_offsets, gpu_nl_offsets)
        assert np.array_equal(cpu_nl_neighbors, gpu_nl_neighbors)

    bench_args = ("master_key", bench_size, 8, 0, 0.0, 0.0, False)
    cpu1_time: float | None = None
    if RUN_SINGLE_THREAD_BENCH:
        cpu1_time = 0.0
        for _ in range(repeats):
            start = time.perf_counter()
            _ = core_engine.py_generate_universe_config(*bench_args, cpu_threads=1)
            cpu1_time += time.perf_counter() - start
        cpu1_time /= repeats

    cpu_time = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        _ = core_engine.py_generate_universe_config(*bench_args, cpu_threads=cpu_threads)
        cpu_time += time.perf_counter() - start
    cpu_time /= repeats

    gpu_time = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        _ = core_engine.py_generate_universe_gpu_config(
            *bench_args,
            True,
            True,
            cpu_threads=cpu_threads,
            gpu_stripe_height=gpu_stripe_height,
            prefer_gpu=True,
        )
        gpu_time += time.perf_counter() - start
    gpu_time /= repeats

    gpu_vs_rayon = cpu_time / gpu_time if gpu_time > 0 else float("inf")
    if cpu1_time is not None:
        rayon_speedup = cpu1_time / cpu_time if cpu_time > 0 else float("inf")
        gpu_vs_cpu1 = cpu1_time / gpu_time if gpu_time > 0 else float("inf")
        print(
            "=== UNIVERSE GENERATION BENCHMARK ===\n"
            f"CPU(1):              {cpu1_time:.4f}s\n"
            f"CPU({cpu_threads}):       {cpu_time:.4f}s\n"
            f"GPU:                 {gpu_time:.4f}s\n"
            f"Rayon speedup:       {rayon_speedup:.2f}x\n"
            f"GPU/CPU(1):          {gpu_vs_cpu1:.2f}x\n"
            f"GPU/CPU({cpu_threads}):   {gpu_vs_rayon:.2f}x\n"
            f"Size:                {bench_size}x{bench_size}\n"
            f"Repeats:             {repeats}"
        )
    else:
        print(
            "=== UNIVERSE GENERATION BENCHMARK ===\n"
            f"CPU(1):              skipped\n"
            f"CPU({cpu_threads}):       {cpu_time:.4f}s\n"
            f"GPU:                 {gpu_time:.4f}s\n"
            f"GPU/CPU({cpu_threads}):   {gpu_vs_rayon:.2f}x\n"
            f"Size:                {bench_size}x{bench_size}\n"
            f"Repeats:             {repeats}"
        )
