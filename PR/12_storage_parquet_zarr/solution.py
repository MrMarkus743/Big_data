"""
Практическая работа № 12.
Parquet partitioning, Memory Mapping, обработка CSV частями и Zarr.
"""

from __future__ import annotations

import multiprocessing as mp
import tarfile
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import zarr

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"

TAXI_CSV = DATA_DIR / "yellow_tripdata_2020-01.csv"
ZARR_ARCHIVE = DATA_DIR / "db.zarr.tar.gz"
ZARR_SOURCE_DIR = DATA_DIR / "db.zarr"

PARTITIONED_DIR = DATA_DIR / "taxi_partitioned"
CHUNKED_PARQUET = DATA_DIR / "yellow_tripdata_chunked.parquet"
MEMMAP_FILE = DATA_DIR / "memmap_demo.dat"

ALL_CALLS_SEQUENTIAL = DATA_DIR / "all_calls.zarr"
ALL_CALLS_PARALLEL = DATA_DIR / "all_calls_parallel.zarr"

# Размер и тип массива соответствуют примеру из методички.
MEMMAP_SIZE_GB = 2
CSV_CHUNK_SIZE = 250_000
ZARR_CHUNK_ROWS = 20_000
ZARR_SAMPLE_COLUMNS = 210
ZARR_WORKERS = max(1, min(4, mp.cpu_count() or 1))


def prepare_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {description}: {path}\n"
            "Поместите файл в каталог data/ и повторите запуск."
        )


# 1. Parquet partitioning

def partition_taxi_dataset() -> None:
    print("\n1. PARQUET PARTITIONING")
    require_file(TAXI_CSV, "Taxi CSV")

    table = pacsv.read_csv(TAXI_CSV)
    print(f"Исходная таблица: {table.num_rows:,} строк, {table.num_columns} столбцов")

    required_columns = {"VendorID", "passenger_count"}
    missing = required_columns.difference(table.column_names)
    if missing:
        raise ValueError(f"В CSV отсутствуют необходимые столбцы: {sorted(missing)}")

    frame = table.to_pandas()
    before = len(frame)
    frame = frame.dropna(subset=["VendorID", "passenger_count"])
    print(f"Строк до удаления пропусков: {before:,}")
    print(f"Строк после удаления пропусков: {len(frame):,}")
    print(f"Удалено строк: {before - len(frame):,}")

    if PARTITIONED_DIR.exists():
        import shutil
        shutil.rmtree(PARTITIONED_DIR)
    PARTITIONED_DIR.mkdir(parents=True)

    partition_table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_to_dataset(
        partition_table,
        root_path=str(PARTITIONED_DIR),
        partition_cols=["VendorID", "passenger_count"],
        existing_data_behavior="overwrite_or_ignore",
    )

    dataset = ds.dataset(PARTITIONED_DIR, format="parquet", partitioning="hive")
    print(f"Создано секционированных файлов: {len(list(PARTITIONED_DIR.rglob('*.parquet')))}")
    print(f"Структура секционирования: {PARTITIONED_DIR}")
    print(f"Чтение всего набора из секций: {dataset.count_rows():,} строк")

    vendor_values = sorted(
        int(value) for value in frame["VendorID"].dropna().unique()
    )
    passenger_values = sorted(
        int(value) for value in frame["passenger_count"].dropna().unique()
    )
    if vendor_values and passenger_values:
        vendor_value = vendor_values[0]
        passenger_value = passenger_values[0]
        filtered = dataset.to_table(
            filter=(
                (ds.field("VendorID") == vendor_value)
                & (ds.field("passenger_count") == passenger_value)
            )
        )
        print(
            f"Чтение секции VendorID={vendor_value}, "
            f"passenger_count={passenger_value}: {filtered.num_rows:,} строк"
        )

    partition_counts = (
        frame.groupby(["VendorID", "passenger_count"], observed=True)
        .size()
        .sort_values(ascending=False)
        .head(12)
    )
    labels = [f"V{int(v)} / P{int(p)}" for v, p in partition_counts.index]
    plt.figure(figsize=(10, 5))
    plt.bar(labels, partition_counts.values)
    plt.title("Самые крупные секции Taxi Dataset")
    plt.xlabel("VendorID / passenger_count")
    plt.ylabel("Количество поездок")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    chart_path = IMAGES_DIR / "parquet_partitioning.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()
    print(f"График секционирования сохранён: {chart_path}")


# 2. Memory Mapping and chunked CSV -> Parquet

def demonstrate_memmap() -> None:
    print("\\n2. MEMORY MAPPING")
    shape = (MEMMAP_SIZE_GB * 1024, 1024, 1024)
    element_count = int(np.prod(shape))

    mapped = np.memmap(
        MEMMAP_FILE,
        mode="w+",
        dtype=np.int8,
        shape=shape,
    )
    print(f"Создан memmap: {MEMMAP_FILE}")
    print(f"Размер: {MEMMAP_SIZE_GB} GiB; элементов: {element_count:,}")
    print(f"Последние 10 элементов до изменения: {mapped[-1, -1, :10]}")
    mapped += 2
    mapped.flush()
    del mapped

    read_only = np.memmap(MEMMAP_FILE, mode="r", dtype=np.int8)
    print(f"Форма при повторном открытии без shape: {read_only.shape}")
    print(f"Последние 10 элементов после изменения: {read_only[-10:]}")
    del read_only

    # Режим c (copy-on-write): изменение видно в отображении,
    # но не сохраняется в исходном файле.
    cow = np.memmap(MEMMAP_FILE, mode="c", dtype=np.int8)
    original_value = int(cow[0])
    cow[0] = 99
    print(f"Copy-on-Write: значение в отображении = {int(cow[0])}")
    del cow

    check = np.memmap(MEMMAP_FILE, mode="r", dtype=np.int8)
    print(
        "Значение в файле после закрытия COW-отображения = "
        f"{int(check[0])} (до изменения было {original_value})"
    )
    del check


def convert_csv_in_chunks() -> None:
    print("\n3. CHUNKED CSV -> PARQUET")
    require_file(TAXI_CSV, "Taxi CSV")

    if CHUNKED_PARQUET.exists():
        CHUNKED_PARQUET.unlink()

    writer = None
    target_schema = None
    total_rows = 0
    chunk_count = 0
    start = time.perf_counter()

    try:
        for frame in pd.read_csv(TAXI_CSV, chunksize=CSV_CHUNK_SIZE, low_memory=False):
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                target_schema = table.schema
                writer = pq.ParquetWriter(
                    CHUNKED_PARQUET,
                    target_schema,
                    compression="snappy",
                )
            else:
                table = table.cast(target_schema)
            writer.write_table(table, row_group_size=len(frame))
            total_rows += len(frame)
            chunk_count += 1
            print(f"Обработана порция {chunk_count}: {len(frame):,} строк")
    finally:
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - start
    if writer is None:
        raise RuntimeError("CSV не содержит данных.")

    parquet_file = pq.ParquetFile(CHUNKED_PARQUET)
    print(f"Всего строк: {total_rows:,}")
    print(f"Порций CSV: {chunk_count}")
    print(f"Row Groups в Parquet: {parquet_file.metadata.num_row_groups}")
    print(f"Время преобразования: {elapsed:.2f} с")
    if parquet_file.metadata.num_row_groups:
        first_group = parquet_file.read_row_group(0)
        print(f"Чтение Row Group 0: {first_group.num_rows:,} строк")


# 4. Zarr source archive inspection

def extract_zarr_archive() -> Path:
    require_file(ZARR_ARCHIVE, "архив db.zarr.tar.gz")
    if ZARR_SOURCE_DIR.exists():
        import shutil
        shutil.rmtree(ZARR_SOURCE_DIR)
    ZARR_SOURCE_DIR.mkdir(parents=True)

    with tarfile.open(ZARR_ARCHIVE, "r:gz") as archive:
        # Защита от выхода путей за каталог назначения.
        destination = ZARR_SOURCE_DIR.resolve()
        for member in archive.getmembers():
            target = (ZARR_SOURCE_DIR / member.name).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError(f"Недопустимый путь в tar-архиве: {member.name}")
        try:
            archive.extractall(ZARR_SOURCE_DIR, filter="data")
        except TypeError:
            archive.extractall(ZARR_SOURCE_DIR)

    candidates = [p for p in ZARR_SOURCE_DIR.rglob(".zgroup")]
    if candidates:
        return min((p.parent for p in candidates), key=lambda item: len(item.parts))
    # Zarr v3 stores use zarr.json.
    candidates = [p for p in ZARR_SOURCE_DIR.rglob("zarr.json")]
    if candidates:
        return min((p.parent for p in candidates), key=lambda item: len(item.parts))
    raise FileNotFoundError("В архиве не найдена корневая группа Zarr (.zgroup/zarr.json).")


def open_zarr_group(path: Path, mode: str = "r"):
    return zarr.open_group(str(path), mode=mode)


def walk_zarr_group(group: Any, prefix: str = "") -> None:
    """Рекурсивно вывести группы и массивы, совместимо с Zarr v2."""
    for name in sorted(group.group_keys()):
        child = group[name]
        child_path = f"{prefix}/{name}".strip("/")
        print(f"[GROUP] {child_path}/")
        walk_zarr_group(child, child_path)

    for name in sorted(group.array_keys()):
        array = group[name]
        array_path = f"{prefix}/{name}".strip("/")
        print(
            f"[ARRAY] {array_path}: shape={array.shape}, "
            f"dtype={array.dtype}, chunks={array.chunks}, "
            f"compressor={getattr(array, 'compressor', None)}"
        )


def find_chromosome_records(group: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Найти группы, содержащие массивы calls и positions."""
    records: list[dict[str, Any]] = []
    array_names = set(group.array_keys())

    if "calls" in array_names and "positions" in array_names:
        calls = group["calls"]
        positions = group["positions"]
        if len(calls.shape) != 2:
            raise ValueError(f"{prefix}/calls должен быть двумерным, получено {calls.shape}")
        if calls.shape[1] != ZARR_SAMPLE_COLUMNS:
            raise ValueError(
                f"{prefix}/calls: ожидалось {ZARR_SAMPLE_COLUMNS} образцов, "
                f"получено {calls.shape[1]}"
            )
        records.append(
            {
                "name": prefix or "/",
                "calls_path": f"{prefix}/calls".strip("/"),
                "positions_shape": positions.shape,
                "rows": int(calls.shape[0]),
            }
        )

    for name in sorted(group.group_keys()):
        child_prefix = f"{prefix}/{name}".strip("/")
        records.extend(find_chromosome_records(group[name], child_prefix))

    return records


def inspect_zarr_database() -> tuple[Path, list[dict[str, Any]]]:
    print("\n4. ZARR DATABASE INSPECTION")
    source_path = extract_zarr_archive()
    root = open_zarr_group(source_path, mode="r")
    print(f"Корневая группа: {source_path}")
    print("Дерево Zarr:")
    if hasattr(root, "tree"):
        print(root.tree())
    else:
        walk_zarr_group(root)
    print("\nПодробный обход:")
    walk_zarr_group(root)

    records = find_chromosome_records(root)
    if not records:
        raise RuntimeError(
            "Не найдены группы, содержащие двумерный массив calls и массив positions. "
            "Проверьте фактическую структуру db.zarr."
        )

    records.sort(key=lambda item: item["name"])
    total_markers = sum(item["rows"] for item in records)
    print(f"\nНайдено групп с calls/positions: {len(records)}")
    for item in records:
        print(
            f"{item['name']}: calls rows={item['rows']:,}, "
            f"positions shape={item['positions_shape']}"
        )
    print(f"Суммарное количество маркеров: {total_markers:,}")

    chromosome_labels = [item["name"].replace("chromosome-", "Chr ") for item in records]
    chromosome_counts = [item["rows"] for item in records]
    plt.figure(figsize=(12, 5))
    plt.bar(chromosome_labels, chromosome_counts)
    plt.title("Количество маркеров по хромосомам")
    plt.xlabel("Хромосома")
    plt.ylabel("Количество маркеров")
    plt.xticks(rotation=45)
    plt.tight_layout()
    chart_path = IMAGES_DIR / "zarr_chromosome_markers.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()
    print(f"График распределения маркеров сохранён: {chart_path}")

    return source_path, records


# 5. Build all_calls.zarr sequentially and in parallel

def build_write_tasks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Разбить итоговый массив на непересекающиеся целевые Zarr chunks."""
    offsets = []
    cursor = 0
    for record in records:
        offsets.append((record, cursor, cursor + record["rows"]))
        cursor += record["rows"]

    tasks = []
    for target_start in range(0, cursor, ZARR_CHUNK_ROWS):
        target_stop = min(target_start + ZARR_CHUNK_ROWS, cursor)
        segments = []
        for record, source_start, source_stop in offsets:
            overlap_start = max(target_start, source_start)
            overlap_stop = min(target_stop, source_stop)
            if overlap_start < overlap_stop:
                segments.append(
                    {
                        "source_array": record["calls_path"],
                        "source_start": overlap_start - source_start,
                        "source_stop": overlap_stop - source_start,
                        "target_start": overlap_start - target_start,
                        "target_stop": overlap_stop - target_start,
                    }
                )
        tasks.append(
            {
                "source_store": str(ZARR_SOURCE_DIR),
                "target_store": None,
                "target_start": target_start,
                "target_stop": target_stop,
                "segments": segments,
            }
        )
    return tasks


def write_one_target_chunk(task: dict[str, Any]) -> int:
    """Worker: записывает один целевой chunk; разные процессы не делят chunks."""
    source_root = zarr.open_group(task["source_store"], mode="r")
    target = zarr.open_array(task["target_store"], mode="r+")
    chunk_rows = task["target_stop"] - task["target_start"]
    buffer = np.empty((chunk_rows, ZARR_SAMPLE_COLUMNS), dtype=np.uint8)

    for segment in task["segments"]:
        source = source_root[segment["source_array"]]
        values = np.asarray(
            source[segment["source_start"]:segment["source_stop"], :],
            dtype=np.uint8,
        )
        buffer[segment["target_start"]:segment["target_stop"], :] = values

    target[task["target_start"]:task["target_stop"], :] = buffer
    return chunk_rows


def create_target_array(path: Path, total_markers: int) -> None:
    if path.exists():
        import shutil
        shutil.rmtree(path)

    # Zarr v2 API (zarr<3): chunks, dtype, compressor and shape.
    zarr.open(
        str(path),
        mode="w",
        shape=(total_markers, ZARR_SAMPLE_COLUMNS),
        chunks=(ZARR_CHUNK_ROWS, ZARR_SAMPLE_COLUMNS),
        dtype="uint8",
    )


def run_sequential_write(source_path: Path, records: list[dict[str, Any]]) -> float:
    print("\n5. SEQUENTIAL ZARR WRITE")
    total_markers = sum(item["rows"] for item in records)
    create_target_array(ALL_CALLS_SEQUENTIAL, total_markers)

    tasks = build_write_tasks(records)
    for task in tasks:
        task["source_store"] = str(source_path)
        task["target_store"] = str(ALL_CALLS_SEQUENTIAL)

    start = time.perf_counter()
    for index, task in enumerate(tasks, start=1):
        write_one_target_chunk(task)
        if index == 1 or index % 10 == 0 or index == len(tasks):
            print(f"Записано chunks: {index}/{len(tasks)}")
    elapsed = time.perf_counter() - start

    result = zarr.open_array(str(ALL_CALLS_SEQUENTIAL), mode="r")
    print(f"Итоговый массив: shape={result.shape}, dtype={result.dtype}, chunks={result.chunks}")
    print(f"Время последовательной записи: {elapsed:.2f} с")
    return elapsed


def run_parallel_write(source_path: Path, records: list[dict[str, Any]]) -> float:
    print("\n6. PARALLEL ZARR WRITE")
    total_markers = sum(item["rows"] for item in records)
    create_target_array(ALL_CALLS_PARALLEL, total_markers)

    tasks = build_write_tasks(records)
    for task in tasks:
        task["source_store"] = str(source_path)
        task["target_store"] = str(ALL_CALLS_PARALLEL)

    start = time.perf_counter()
    with mp.Pool(processes=ZARR_WORKERS) as pool:
        completed = 0
        for rows_written in pool.imap_unordered(write_one_target_chunk, tasks):
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == len(tasks):
                print(f"Записано chunks: {completed}/{len(tasks)}")
    elapsed = time.perf_counter() - start

    result = zarr.open_array(str(ALL_CALLS_PARALLEL), mode="r")
    print(f"Итоговый массив: shape={result.shape}, dtype={result.dtype}, chunks={result.chunks}")
    print(f"Время параллельной записи ({ZARR_WORKERS} процессов): {elapsed:.2f} с")
    return elapsed


def compare_zarr_outputs(sequential_time: float, parallel_time: float) -> None:
    sequential = zarr.open_array(str(ALL_CALLS_SEQUENTIAL), mode="r")
    parallel = zarr.open_array(str(ALL_CALLS_PARALLEL), mode="r")

    if sequential.shape != parallel.shape:
        raise AssertionError("Размеры последовательного и параллельного массивов различаются.")

    # Сверка небольших выборок, чтобы не загружать весь массив в RAM.
    sample_rows = min(1000, sequential.shape[0])
    same = np.array_equal(sequential[:sample_rows, :], parallel[:sample_rows, :])
    print("\n7. COMPARISON")
    print(f"Проверка первых {sample_rows:,} строк: {'совпадают' if same else 'НЕ совпадают'}")
    if not same:
        raise AssertionError("Результаты последовательной и параллельной записи различаются.")

    print(f"Последовательная запись: {sequential_time:.2f} с")
    print(f"Параллельная запись: {parallel_time:.2f} с")
    if parallel_time > 0:
        print(f"Отношение sequential/parallel: {sequential_time / parallel_time:.2f}x")

    plt.figure(figsize=(8, 5))
    methods = ["Последовательная", "Параллельная"]
    times = [sequential_time, parallel_time]
    bars = plt.bar(methods, times)
    plt.title("Сравнение времени записи массива Zarr")
    plt.ylabel("Время, секунды")
    plt.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f} с",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    chart_path = IMAGES_DIR / "zarr_write_comparison.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()
    print(f"График сравнения записи сохранён: {chart_path}")


def main() -> None:
    prepare_directories()
    print("ПРАКТИЧЕСКАЯ РАБОТА №12: PARQUET, MEMORY MAPPING И ZARR")

    partition_taxi_dataset()
    demonstrate_memmap()
    convert_csv_in_chunks()

    source_path, records = inspect_zarr_database()
    sequential_time = run_sequential_write(source_path, records)
    parallel_time = run_parallel_write(source_path, records)
    compare_zarr_outputs(sequential_time, parallel_time)

    print("\nРабота завершена.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
