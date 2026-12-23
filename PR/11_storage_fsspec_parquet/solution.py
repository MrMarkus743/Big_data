"""Практическое занятие № 6.1: fsspec и колоночный формат Parquet.

Реализация автоматического скачивания исходных датасетов по ссылкам кафедры,
инспекция fsspec, метаданных Parquet, бенчмарк компрессии (Snappy vs ZSTD)
и исследование RLE-кодирования.
"""

import time
import urllib.parse
from pathlib import Path

import fsspec
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from fsspec.implementations.zip import ZipFileSystem

current_dir = Path(__file__).resolve().parent
data_dir = current_dir / "data"
data_dir.mkdir(exist_ok=True)

images_dir = current_dir / "images"
images_dir.mkdir(exist_ok=True)

# Ссылки из методических указаний кафедры
GITHUB_ZIP_URL = (
    "https://raw.githubusercontent.com/tiagoantao/python-performance/"
    "master/08-persistence/sec1-fsspec/dummy.zip"
)
YANDEX_DISK_PUBLIC_URL = "https://disk.yandex.ru/d/UVdH9zVhbHTrVw"


def download_stream(url: str, dest_path: Path, description: str) -> None:
    """Потоковая загрузка файла по прямому URL с выводом прогресса."""
    print(f"Загрузка: {description} -> {dest_path.name}")
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0))
    chunk_size = 1024 * 1024  # 1 МБ
    downloaded = 0

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = (downloaded / total_bytes) * 100
                    mb_down = downloaded / (1024 * 1024)
                    mb_total = total_bytes / (1024 * 1024)
                    print(
                        f"\r  Прогресс: {pct:.1f}% ({mb_down:.1f}/{mb_total:.1f} МБ)",
                        end="",
                    )
    print("\n  Загрузка успешно завершена.")


def ensure_yandex_disk_file(public_url: str, target_dir: Path) -> Path:
    """Скачивание файла с публичной ссылки Яндекс.Диска через официальный REST API."""
    # Проверяем, может файл уже лежит на диске
    for existing_file in target_dir.glob("yellow_tripdata*.csv*"):
        if existing_file.stat().st_size > 100_000:
            print(f"Обнаружен локальный файл датасета: {existing_file.name}")
            return existing_file

    print(f"Запрос прямой ссылки для Яндекс.Диска ({public_url})...")
    api_endpoint = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
    params = {"public_key": public_url}

    resp = requests.get(api_endpoint, params=params, timeout=15)
    resp.raise_for_status()
    download_info = resp.json()

    direct_url = download_info.get("href")
    if not direct_url:
        raise RuntimeError(f"Не удалось получить прямую ссылку: {download_info}")

    # Извлекаем оригинальное имя файла из параметров ответа
    parsed = urllib.parse.urlparse(direct_url)
    qs = urllib.parse.parse_qs(parsed.query)
    filename = qs.get("filename", ["yellow_tripdata_2020-01.csv"])[0]
    out_file = target_dir / filename

    download_stream(direct_url, out_file, "Датасет такси с Яндекс.Диска")
    return out_file


def ensure_github_zip(target_dir: Path) -> Path:
    """Скачивание оригинального dummy.zip из репозитория книги через GitHub raw."""
    zip_path = target_dir / "dummy.zip"
    if zip_path.exists() and zip_path.stat().st_size > 0:
        print(f"Обнаружен локальный архив: {zip_path.name}")
        return zip_path

    try:
        download_stream(GITHUB_ZIP_URL, zip_path, "Архив dummy.zip из GitHub")
    except Exception as exc:
        print(f"Ошибка загрузки с GitHub ({exc}), пробуем зеркало master...")
        alt_url = "https://github.com/tiagoantao/python-performance/raw/master/08-persistence/sec1-fsspec/dummy.zip"
        download_stream(alt_url, zip_path, "Зеркало dummy.zip")

    return zip_path


def run_fsspec_pipeline(zip_archive: Path) -> None:
    """Шаг 1: Работа с fsspec, ZipFileSystem и цепочками URL."""
    print("ЭТАП 1: АБСТРАКЦИЯ ФАЙЛОВЫХ СИСТЕМ (FSSPEC)")

    # 1. Инспекция архива через fsspec ZipFileSystem
    zfs = ZipFileSystem(str(zip_archive))
    csv_files = [f for f in zfs.find("") if f.endswith(".csv")]
    print(f"Файлы внутри архива: {csv_files}")

    for fname in csv_files:
        with zfs.open(fname) as f:
            df = pd.read_csv(f)
            print(f"Файл {fname}: строк={len(df)}, колонок={len(df.columns)}")
            print(df.describe())

    # 2. Чтение по цепочке URL (URL Chaining) без распаковки на диск
    first_csv = csv_files[0] if csv_files else "dummy1.csv"
    chained_url = f"zip://{first_csv}::{zip_archive.resolve()}"
    print(f"\nЧтение через цепочку URL: {chained_url}")
    with fsspec.open(chained_url, "rt") as f:
        direct_df = pd.read_csv(f)
        print("Содержимое таблицы:")
        print(direct_df)


def inspect_parquet_internals(source_csv: Path) -> pa.Table:
    """Шаг 2: Конвертация CSV такси в Parquet и детальная инспекция схемы."""
    print("\nЭТАП 2: ИНСПЕКЦИЯ МЕТАДАННЫХ PARQUET (PYARROW)")

    print(f"Чтение {source_csv.name} в PyArrow Table...")
    # Ограничиваем срез до 300 000 строк для быстрого бенчмарка в лабораторных условиях
    read_options = pa.csv.ReadOptions(block_size=10 * 1024 * 1024)
    table = pa.csv.read_csv(source_csv, read_options=read_options)
    if table.num_rows > 300_000:
        table = table.slice(0, 300_000)

    parquet_path = data_dir / "202001_sample.parquet"
    pq.write_table(table, parquet_path, compression="SNAPPY")

    parquet_file = pq.ParquetFile(parquet_path)
    meta = parquet_file.metadata

    print(f"Число строк в выборке: {meta.num_rows:,}")
    print(f"Число колонок: {meta.num_columns}")
    print(f"Число групп строк (Row Groups): {meta.num_row_groups}")

    row_group = meta.row_group(0)
    print(f"Общий несжатый размер группы строк: {row_group.total_byte_size:,} байт")

    # Ищем числовую колонку с чаевыми или стоимостью (tip_amount / total_amount)
    col_idx = None
    for idx, col_name in enumerate(table.column_names):
        if "tip" in col_name.lower() or "amount" in col_name.lower():
            col_idx = idx
            break
    if col_idx is None:
        col_idx = 0

    target_col = row_group.column(col_idx)
    print(f"\nМетаданные колонки '{target_col.path_in_schema}':")
    print(f"  Физический тип: {target_col.physical_type}")
    print(f"  Алгоритм сжатия: {target_col.compression}")
    if target_col.statistics:
        print(
            f"  Статистика min/max: [{target_col.statistics.min}, {target_col.statistics.max}]"
        )
        print(f"  Пропущенных значений: {target_col.statistics.null_count}")

    return table


def benchmark_compression_and_rle(table: pa.Table) -> None:
    """Шаг 3: Сравнение алгоритмов сжатия (Snappy vs ZSTD) и эффекта RLE."""
    print("\nЭТАП 3: БЕНЧМАРК АЛГОРИТМОВ СЖАТИЯ И КОДИРОВАНИЯ RLE")

    snappy_file = data_dir / "bench_snappy.parquet"
    zstd_file = data_dir / "bench_zstd.parquet"

    t0 = time.perf_counter()
    pq.write_table(table, snappy_file, compression="SNAPPY")
    t_snappy = time.perf_counter() - t0

    t0 = time.perf_counter()
    pq.write_table(table, zstd_file, compression="ZSTD")
    t_zstd = time.perf_counter() - t0

    snappy_kb = snappy_file.stat().st_size / 1024
    zstd_kb = zstd_file.stat().st_size / 1024

    print(f"Snappy: {snappy_kb:.1f} КБ, время записи: {t_snappy:.4f} с")
    print(f"ZSTD:   {zstd_kb:.1f} КБ, время записи: {t_zstd:.4f} с")

    # Исследование кодирования RLE на упорядоченных данных
    # Выбираем первую строковую или целочисленную категориальную колонку (например VendorID)
    cat_col_name = "VendorID" if "VendorID" in table.column_names else table.column_names[0]
    raw_col = table[cat_col_name]

    # Создаем отсортированную версию для проверки сжатия серий RLE
    sorted_indices = pc.sort_indices(raw_col)
    sorted_col = raw_col.take(sorted_indices)

    rle_table = pa.Table.from_arrays([raw_col, sorted_col], names=["unordered", "ordered"])
    rle_file = data_dir / "bench_rle.parquet"
    pq.write_table(rle_table, rle_file)

    rle_meta = pq.ParquetFile(rle_file).metadata.row_group(0)
    unord_size = rle_meta.column(0).total_compressed_size
    ord_size = rle_meta.column(1).total_compressed_size

    print(f"\nИсследование RLE на колонке '{cat_col_name}':")
    print(f"  Неотсортированная (unordered): {unord_size:,} байт")
    print(f"  Отсортированная (ordered RLE): {ord_size:,} байт")
    print(f"  Фактор сжатия: {unord_size / max(ord_size, 1):.1f}x")

    save_visualizations(snappy_kb, zstd_kb, unord_size, ord_size)


def save_visualizations(
    snappy_kb: float,
    zstd_kb: float,
    unord_b: int,
    ord_b: int,
) -> None:
    """Сохранение графиков в папку images."""
    # 1. Snappy vs ZSTD
    plt.figure(figsize=(7, 4.5))
    bars1 = plt.bar(
        ["Snappy", "Zstandard (ZSTD)"],
        [snappy_kb, zstd_kb],
        color=["#3498db", "#2ecc71"],
        width=0.45,
        edgecolor="black",
        alpha=0.85,
    )
    plt.ylabel("Размер файла (КБ)")
    plt.title("Сравнение размера Parquet: Snappy vs ZSTD")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars1:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(snappy_kb, zstd_kb) * 0.02,
            f"{h:.1f} КБ",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    chart1 = images_dir / "parquet_compression_benchmark.png"
    plt.savefig(chart1, dpi=150)
    plt.close()
    print(f"График сохранен: {chart1}")

    # 2. Влияние RLE
    plt.figure(figsize=(7, 4.5))
    bars2 = plt.bar(
        ["Unordered", "Ordered (RLE)"],
        [unord_b, ord_b],
        color=["#e74c3c", "#9b59b6"],
        width=0.45,
        edgecolor="black",
        alpha=0.85,
    )
    plt.yscale("log")
    plt.ylabel("Размер на диске в байтах (лог. шкала)")
    plt.title("Влияние сортировки данных на эффективность сжатия (RLE)")
    plt.grid(axis="y", linestyle="--", alpha=0.5, which="both")

    for bar in bars2:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.25,
            f"{int(h):,} B",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    chart2 = images_dir / "rle_encoding_comparison.png"
    plt.savefig(chart2, dpi=150)
    plt.close()
    print(f"График сохранен: {chart2}")


def main() -> None:
    # Шаг 0: Скачивание реальных файлов из методички в папку data
    zip_file = ensure_github_zip(data_dir)
    taxi_csv = ensure_yandex_disk_file(YANDEX_DISK_PUBLIC_URL, data_dir)

    # Запуск этапов методички
    run_fsspec_pipeline(zip_file)
    arrow_table = inspect_parquet_internals(taxi_csv)
    benchmark_compression_and_rle(arrow_table)


if __name__ == "__main__":
    main()