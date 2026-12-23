from __future__ import annotations

import importlib
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
FILTER_MODULE = ROOT / "my_cython_filter.pyx"
FUNCTIONS_MODULE = ROOT / "my_functions.pyx"

REPEATS = 5
ADD4_ITERATIONS = 5_000_000


def prepare_directories() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)


def write_cython_sources() -> None:
    FILTER_MODULE.write_text(
        r"""# cython: language_level=3
import numpy as np
cimport numpy as cnp
cnp.import_array()

ctypedef cnp.float32_t FLOAT_t

def darken_naive(float[:, :, :] image, float[:, :] darken_filter):
    cdef int nrows = image.shape[0]
    cdef int ncols = image.shape[1]
    cdef int row, col
    cdef float pixel_r, pixel_g, pixel_b, mean, dark_pixel
    cdef cnp.ndarray[cnp.uint8_t, ndim=2] dark_image = np.empty(
        (nrows, ncols), dtype=np.uint8
    )

    for row in range(nrows):
        for col in range(ncols):
            pixel_r = image[row, col, 0]
            pixel_g = image[row, col, 1]
            pixel_b = image[row, col, 2]
            mean = (pixel_r + pixel_g + pixel_b) / 3.0
            dark_pixel = darken_filter[row, col]
            dark_image[row, col] = <cnp.uint8_t>(
                mean * (255.0 - dark_pixel) / 255.0
            )

    return dark_image


def darken_annotated(
    cnp.ndarray[cnp.uint8_t, ndim=3] image,
    cnp.ndarray[cnp.uint8_t, ndim=2] darken_filter
):
    cdef int nrows = image.shape[0]
    cdef int ncols = image.shape[1]
    cdef int row, col
    cdef int mean
    cdef cnp.uint8_t dark_pixel
    cdef cnp.ndarray[cnp.uint8_t, ndim=2] dark_image = np.empty(
        (nrows, ncols), dtype=np.uint8
    )

    for row in range(nrows):
        for col in range(ncols):
            mean = (
                <int>image[row, col, 0]
                + <int>image[row, col, 1]
                + <int>image[row, col, 2]
            ) // 3
            dark_pixel = darken_filter[row, col]
            dark_image[row, col] = <cnp.uint8_t>(
                mean * (255 - dark_pixel) // 255
            )

    return dark_image
""",
        encoding="utf-8",
    )

    FUNCTIONS_MODULE.write_text(
        r"""# cython: language_level=3

def add4(my_number):
    i = my_number + 4
    return i

def add4_annotated(int my_number):
    cdef int i
    i = my_number + 4
    return i
""",
        encoding="utf-8",
    )


def load_or_create_image() -> tuple[np.ndarray, np.ndarray]:
    image_path = DATA_DIR / "input.png"
    if image_path.exists():
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        print(f"Загружено пользовательское изображение: {image_path}")
    else:
        height, width = 612, 612
        y, x = np.mgrid[0:height, 0:width]
        image = np.empty((height, width, 3), dtype=np.uint8)
        image[:, :, 0] = (x * 255 // max(width - 1, 1)).astype(np.uint8)
        image[:, :, 1] = (y * 255 // max(height - 1, 1)).astype(np.uint8)
        image[:, :, 2] = ((x + y) * 255 // (height + width - 2)).astype(np.uint8)
        print("data/input.png не найден: создано тестовое RGB-изображение 612x612.")

    height, width = image.shape[:2]
    mask = np.tile(
        np.linspace(0, 255, width, dtype=np.uint8),
        (height, 1),
    )
    return image, mask


def install_cython_importer() -> None:
    import pyximport

    pyximport.install(
        language_level=3,
        setup_args={"include_dirs": np.get_include()},
        inplace=True,
    )


def median_runtime(function, *args, repeats: int = REPEATS) -> float:
    function(*args)  # прогрев и проверка успешного вызова
    measurements = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        measurements.append(time.perf_counter() - start)
    return statistics.median(measurements)


def run_image_experiment() -> None:
    print("\n1. ОБРАБОТКА ИЗОБРАЖЕНИЯ CYTHON")
    image_u8, mask_u8 = load_or_create_image()
    image_f32 = image_u8.astype(np.float32)
    mask_f32 = mask_u8.astype(np.float32)

    import my_cython_filter

    naive_result = my_cython_filter.darken_naive(image_f32, mask_f32)
    annotated_result = my_cython_filter.darken_annotated(image_u8, mask_u8)

    Image.fromarray(image_u8).save(IMAGES_DIR / "original.png")
    Image.fromarray(mask_u8).save(IMAGES_DIR / "filter.png")
    Image.fromarray(naive_result).save(IMAGES_DIR / "darken_naive.png")
    Image.fromarray(annotated_result).save(IMAGES_DIR / "darken_annotated.png")

    difference = np.abs(
        naive_result.astype(np.int16) - annotated_result.astype(np.int16)
    )
    print(f"Размер изображения: {image_u8.shape}")
    print(f"Размер маски: {mask_u8.shape}")
    print(f"Форма результата: {naive_result.shape}")
    print(f"Максимальное абсолютное различие результатов: {difference.max()}")
    print(f"Среднее абсолютное различие результатов: {difference.mean():.6f}")

    naive_time = median_runtime(
        my_cython_filter.darken_naive, image_f32, mask_f32
    )
    annotated_time = median_runtime(
        my_cython_filter.darken_annotated, image_u8, mask_u8
    )
    print(f"darken_naive, медиана {REPEATS} запусков: {naive_time:.6f} с")
    print(f"darken_annotated, медиана {REPEATS} запусков: {annotated_time:.6f} с")
    if annotated_time > 0:
        print(f"Отношение времени naive/annotated: {naive_time / annotated_time:.2f}x")
    print(f"Изображения сохранены в: {IMAGES_DIR}")


def run_add4_experiment() -> None:
    print("\n2. СРАВНЕНИЕ add4 И add4_annotated")
    import my_functions

    print(f"add4(10) = {my_functions.add4(10)}")
    print(f"add4_annotated(10) = {my_functions.add4_annotated(10)}")

    start = time.perf_counter()
    for _ in range(ADD4_ITERATIONS):
        my_functions.add4(10)
    python_time = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(ADD4_ITERATIONS):
        my_functions.add4_annotated(10)
    annotated_time = time.perf_counter() - start

    print(f"Количество вызовов каждой функции: {ADD4_ITERATIONS:,}")
    print(f"Время add4: {python_time:.6f} с")
    print(f"Время add4_annotated: {annotated_time:.6f} с")
    if annotated_time > 0:
        print(f"Ускорение: {python_time / annotated_time:.2f}x")


def generate_cython_annotation() -> None:
    print("\n3. ГЕНЕРАЦИЯ C-КОДА И HTML-АННОТАЦИИ")
    command = [
        sys.executable,
        "-m",
        "cython",
        "-3",
        "-a",
        str(FUNCTIONS_MODULE),
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())

    if result.returncode != 0:
        raise RuntimeError(
            "Не удалось выполнить cython -a. Проверьте установку Cython."
        )

    generated_c = ROOT / "my_functions.c"
    generated_html = ROOT / "my_functions.html"
    print(f"C-файл создан: {generated_c.exists()} ({generated_c.name})")
    print(f"HTML-аннотация создана: {generated_html.exists()} ({generated_html.name})")

    if generated_c.exists():
        source = generated_c.read_text(encoding="utf-8", errors="replace")
        markers = ("add4", "add4_annotated", "__Pyx_PyInt_AddObjC")
        print("Наличие ключевых обозначений в C-файле:")
        for marker in markers:
            print(f"  {marker}: {'найдено' if marker in source else 'не найдено'}")


def main() -> None:
    prepare_directories()
    write_cython_sources()

    print("ПРАКТИЧЕСКАЯ РАБОТА №13: CYTHON")
    print(f"Рабочий каталог: {ROOT}")
    print("Исходные файлы .pyx подготовлены.")

    install_cython_importer()
    run_image_experiment()
    run_add4_experiment()
    generate_cython_annotation()

    print("\nРабота завершена.")
    print("Проверьте изображения в images/ и файлы my_functions.c, my_functions.html.")


if __name__ == "__main__":
    main()
