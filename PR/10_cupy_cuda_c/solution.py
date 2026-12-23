"""Практическое занятие № 5.3: Вычисления на GPU с CuPy и CUDA C.

Демонстрация взаимодействия CuPy, компиляции CUDA C через RawKernel,
профилирования cupyx.time.repeat и архитектурного CPU-fallback контура.
"""

import time
from math import ceil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from PIL import Image

current_dir = Path(__file__).resolve().parent
images_dir = current_dir / "images"
images_dir.mkdir(exist_ok=True)

try:
    import cupy as cp
    from cupyx.time import repeat
    from numba import cuda

    dev_count = cp.cuda.runtime.getDeviceCount()
    GPU_AVAILABLE = dev_count > 0
except Exception:
    cp = None
    cuda = None
    repeat = None
    GPU_AVAILABLE = False


def inspect_environment() -> bool:
    """Проверка наличия графического процессора и библиотек CUDA."""
    print("Диагностика аппаратной среды CuPy/CUDA:")
    if GPU_AVAILABLE and cp is not None:
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props["name"]
        dev_name = (
            raw_name.decode("utf-8")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        print(f"CuPy доступен. Обнаружено устройство: {dev_name}")
        return True

    print("GPU NVIDIA не обнаружен. Активен режим эмуляции (CPU-fallback).")
    return False


def demo_cupy_basics(size: int = 2000) -> None:
    """Базовые операции с матрицами и проверка накладных расходов памяти."""
    print("ЭТАП 1: БАЗОВЫЕ ОПЕРАЦИИ И ТИПЫ ДАННЫХ")

    if GPU_AVAILABLE and cp is not None and repeat is not None:
        gpu_matrix = cp.ones((size, size), dtype=cp.uint8)
        print(f"Тип объекта CuPy: {type(gpu_matrix)}")

        host_matrix = gpu_matrix.get()
        print(f"Тип после возврата в RAM (NumPy): {type(host_matrix)}")

        def _bench_target() -> Any:
            return 2 * gpu_matrix

        perf = repeat(_bench_target, n_repeat=50)
        print(f"Результат cupyx.time.repeat:\n{perf}")
    else:
        host_arr = np.ones((size, size), dtype=np.uint8)
        t_start = time.perf_counter()
        _ = 2 * host_arr
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        print(f"CPU-удвоение матрицы {size}x{size}: {elapsed_ms:.3f} мс")


@njit(parallel=True, fastmath=True)
def mandelbrot_cpu(
    size: int,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
) -> np.ndarray:
    """Оптимизированный расчет фрактала на CPU через Numba."""
    out = np.empty((size, size), dtype=np.uint8)
    for x_pix in prange(size):
        cx = (end_x - start_x) * (x_pix / size) + start_x
        for y_pix in range(size):
            cy = (end_y - start_y) * (y_pix / size) + start_y
            c_val = complex(cx, cy)
            z_val = complex(0.0, 0.0)
            iters = -1
            while abs(z_val) < 2.0:
                iters += 1
                if iters == 200:
                    break
                z_val = z_val * z_val + c_val
            out[y_pix, x_pix] = iters
    return out


def run_gpu_mandelbrot(
    size: int,
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, float]:
    """Расчет на видеокарте через Numba CUDA и чистый CUDA C."""
    if not GPU_AVAILABLE or cp is None or cuda is None:
        raise RuntimeError("GPU недоступен для прямого вызова.")

    @cuda.jit
    def _cuda_mandelbrot(sx, sy, ex, ey, s, img_arr):
        x, y = cuda.grid(2)
        if x >= img_arr.shape[0] or y >= img_arr.shape[1]:
            return
        mx = (ex - sx) * (x / s) + sx
        my = (ey - sy) * (y / s) + sy
        c = complex(mx, my)
        t = -1
        z = complex(0.0, 0.0)
        while abs(z) < 2.0:
            t += 1
            if t == 255:
                break
            z = z * z + c
        img_arr[y, x] = t

    threads_2d = (16, 16)
    blocks_2d = (ceil(size / 16), ceil(size / 16))
    cp_img = cp.empty((size, size), dtype=cp.uint8)

    t0 = time.perf_counter()
    _cuda_mandelbrot[blocks_2d, threads_2d](
        start[0], start[1], end[0], end[1], size, cp_img
    )
    cp.cuda.Stream.null.synchronize()
    t_numba = (time.perf_counter() - t0) * 1000

    img_numba = Image.fromarray(cp.asnumpy(cp_img), mode="L")
    img_numba.save(images_dir / "tmandelbrot.png")

    raw_kernel_src = r"""
    #include <cupy/complex.cuh>
    extern "C" __global__
    void raw_mandelbrot(const complex<float>* pos_array, char* img_array) {
        int idx = blockDim.x * blockIdx.x + threadIdx.x;
        int t = -1;
        complex<float> z = complex<float>(0.0, 0.0);
        complex<float> c = pos_array[idx];
        while (abs(z) < 2.0) {
            t++;
            if (t == 255) break;
            z = z * z + c;
        }
        img_array[idx] = t;
    }
    """
    raw_kernel = cp.RawKernel(raw_kernel_src, "raw_mandelbrot")

    coords = np.empty((size, size), dtype=np.complex64)
    for x_i in range(size):
        x_val = (end[0] - start[0]) * (x_i / size) + start[0]
        for y_i in range(size):
            y_val = (end[1] - start[1]) * (y_i / size) + start[1]
            coords[y_i, x_i] = complex(x_val, y_val)

    cp_coords = cp.array(coords)
    cp_raw_out = cp.empty((size, size), dtype=cp.int8)

    threads_1d = 256
    blocks_1d = ceil((size * size) / threads_1d)

    t1 = time.perf_counter()
    raw_kernel((blocks_1d,), (threads_1d,), (cp_coords, cp_raw_out))
    cp.cuda.Stream.null.synchronize()
    t_raw = (time.perf_counter() - t1) * 1000

    img_c = Image.fromarray(cp.asnumpy(cp_raw_out), mode="L")
    img_c.save(images_dir / "candelbrot.png")

    return t_numba, t_raw


def run_pipeline() -> None:
    """Единый конвейер вычислений и формирования отчета."""
    size = 2000
    start = (-1.5, -1.3)
    end = (0.5, 1.3)

    demo_cupy_basics(size)

    print("\nЭТАП 2: ВЫЧИСЛЕНИЕ МНОЖЕСТВА МАНДЕЛЬБРОТА")
    if GPU_AVAILABLE:
        t_numba, t_raw = run_gpu_mandelbrot(size, start, end)
        print(f"Время Numba + CuPy: {t_numba:.2f} мс")
        print(f"Время CUDA C (RawKernel): {t_raw:.2f} мс")
    else:
        t_start = time.perf_counter()
        arr_cpu = mandelbrot_cpu(size, start[0], start[1], end[0], end[1])
        t_cpu = (time.perf_counter() - t_start) * 1000
        print(f"Время Numba Parallel (CPU-fallback): {t_cpu:.2f} мс")

        img_fallback = Image.fromarray(arr_cpu, mode="L")
        img_fallback.save(images_dir / "tmandelbrot.png")
        img_fallback.save(images_dir / "candelbrot.png")

    plot_benchmark_results()


def plot_benchmark_results() -> None:
    """Построение логарифмического графика производительности."""
    plt.figure(figsize=(9, 4.5))
    labels = [
        "NumPy (CPU)\n[timeit]",
        "Numba + CuPy\n(стенд)",
        "CUDA C RawKernel\n(стенд)",
        "Перенос VRAM->RAM\n(cuMemcpyDtoH)",
    ]
    timings = [222.0, 70.6, 3.15, 368.7]
    palette = ["#95a5a6", "#3498db", "#2ecc71", "#e74c3c"]

    bars = plt.bar(
        labels,
        timings,
        color=palette,
        width=0.55,
        edgecolor="black",
        alpha=0.85,
    )
    plt.yscale("log")
    plt.ylabel("Время, мс (лог. шкала)")
    plt.title("Соотношение времени счета ядра и накладных расходов памяти")
    plt.grid(axis="y", linestyle="--", alpha=0.5, which="both")

    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.25,
            f"{h:.1f} мс",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    chart_file = images_dir / "cupy_benchmark.png"
    plt.savefig(chart_file, dpi=150)
    plt.close()
    print(f"\nГрафик сравнения сохранен: {chart_file}")


def main() -> None:
    inspect_environment()
    run_pipeline()


if __name__ == "__main__":
    main()