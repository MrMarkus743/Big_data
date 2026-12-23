"""Практическая работа № 11: fsspec и Parquet."""
import os
import tempfile
import time
from pathlib import Path

import fsspec
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dotenv import load_dotenv
from fsspec.implementations.github import GithubFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.zip import ZipFileSystem
from pyarrow import csv
from pyarrow.fs import FSSpecHandler, PyFileSystem

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"
GITHUB_USER = "tiagoantao"  # Владелец репозитория с учебными файлами
GITHUB_REPO = "python-performance"
GITHUB_ROOT_PATH = "08-persistence/sec1-fsspec"
GITHUB_ZIP_PATH = "08-persistence/sec1-fsspec/dummy.zip"
TAXI_CSV = DATA_DIR / "yellow_tripdata_2020-01.csv"
PARQUET_FILE = DATA_DIR / "202001.parquet"

# Загружаем локальные секреты из .env (сам файл не должен попадать в Git).
load_dotenv(BASE_DIR / ".env")


def prepare_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def get_zip_list(fs, root_path=""):
    """Рекурсивно найти ZIP-архивы в файловой системе."""
    for root, _, files in fs.walk(root_path):
        for filename in files:
            if filename.lower().endswith(".zip"):
                yield f"{root}/{filename}".lstrip("/")


def get_github_filesystem():
    """Создать GitHub FS; токен берётся из переменной окружения."""
    token = os.getenv("GITHUB_TOKEN")
    username = os.getenv("GITHUB_USERNAME")

    if not token or not username:
        raise RuntimeError(
            "Не заданы GITHUB_TOKEN и/или GITHUB_USERNAME. "
            "Укажи в .env свой GitHub username и Personal Access Token."
        )

    fs = GithubFileSystem(
        GITHUB_USER,
        GITHUB_REPO,
        username=username,
        token=token,
    )
    print("Каталог репозитория:", GITHUB_ROOT_PATH)
    print("Содержимое каталога:", fs.ls(GITHUB_ROOT_PATH))
    return fs


def copy_github_archives(fs, archive_dir):
    """Скопировать найденные архивы в локальную временную папку."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    archives = []
    for index, remote_path in enumerate(get_zip_list(fs, GITHUB_ROOT_PATH)):
        local_path = archive_dir / f"archive_{index}.zip"
        print(f"Копирование {remote_path}")
        fs.get_file(remote_path, str(local_path))
        archives.append((remote_path, local_path))
    if not archives:
        raise FileNotFoundError("В репозитории GitHub не найдено ZIP-архивов.")
    return archives


def describe_csv_files_in_archives(archives):
    """Вывести describe() для CSV-файлов, находящихся внутри ZIP."""
    for remote_path, local_path in archives:
        print(f"\nАрхив: {remote_path}")
        zip_fs = ZipFileSystem(str(local_path))
        for filename in zip_fs.find(""):
            if filename.lower().endswith(".csv"):
                print(f"\nCSV: {filename}")
                with zip_fs.open(filename, "rb") as file:
                    frame = pd.read_csv(file)
                print(frame.describe(include="all"))


def demonstrate_url_chaining(local_archive):
    """Прочитать CSV из локального ZIP без распаковки."""
    zip_fs = ZipFileSystem(str(local_archive))
    csv_files = [p for p in zip_fs.find("") if p.lower().endswith(".csv")]
    if not csv_files:
        return
    url = f"zip://{csv_files[0]}::{local_archive.resolve()}"
    print("\nURL chaining:", url)
    with fsspec.open(url, "rt") as file:
        print(pd.read_csv(file).head())


def demonstrate_github_url_chaining():
    """Прочитать CSV напрямую из ZIP на GitHub через цепочку URL."""
    url = (
        f"zip://dummy1.csv::github://{GITHUB_USER}:{GITHUB_REPO}"
        f"@/{GITHUB_ZIP_PATH}"
    )
    print("\nGitHub URL chaining:", url)
    try:
        with fsspec.open(url, "rt") as file:
            print(pd.read_csv(file).head())
    except Exception as error:
        print(f"Удалённое чтение не выполнено: {error}")


def demonstrate_local_filesystem(local_archive):
    fs = LocalFileSystem()
    print("\nЛокальная файловая система:", fs.ls(str(local_archive.parent)))
    zip_fs = ZipFileSystem(str(local_archive))
    print("Содержимое ZIP:", zip_fs.find(""))


def demonstrate_pyarrow_integration(local_archive):
    """Подключить ZipFileSystem к файловой системе PyArrow."""
    zip_fs = ZipFileSystem(str(local_archive))
    arrow_fs = PyFileSystem(FSSpecHandler(zip_fs))
    csv_files = [p for p in zip_fs.find("") if p.lower().endswith(".csv")]
    if not csv_files:
        return
    table = csv.read_csv(arrow_fs.open_input_stream(csv_files[0]))
    print("\nPyArrow через fsspec:")
    print(f"Строк: {table.num_rows:,}; колонок: {table.num_columns}")
    print(table.schema)


def convert_csv_to_parquet():
    """Прочитать весь Taxi CSV и записать его в Parquet."""
    if not TAXI_CSV.exists():
        raise FileNotFoundError(
            f"Не найден {TAXI_CSV}. Положите CSV в каталог data/."
        )
    print(f"\nЧтение полного датасета {TAXI_CSV.name}")
    table = csv.read_csv(TAXI_CSV)
    print(f"Строк: {table.num_rows:,}; колонок: {table.num_columns}")
    pq.write_table(table, PARQUET_FILE, compression="SNAPPY")
    print(f"CSV: {TAXI_CSV.stat().st_size / 1024**2:.2f} МБ")
    print(f"Parquet: {PARQUET_FILE.stat().st_size / 1024**2:.2f} МБ")
    return table


def inspect_parquet_metadata(parquet_path):
    parquet_file = pq.ParquetFile(parquet_path)
    metadata = parquet_file.metadata
    print("\nМетаданные файла:")
    print(metadata)
    print("\nСхема:")
    print(parquet_file.schema)
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        print(
            f"Row Group {index}: строк={group.num_rows:,}, "
            f"колонок={group.num_columns}, "
            f"размер={group.total_byte_size:,} байт"
        )

    column_name = "tip_amount"
    if column_name not in parquet_file.schema.names:
        raise KeyError(f"В схеме отсутствует колонка {column_name}.")
    column_index = parquet_file.schema.names.index(column_name)
    for index in range(metadata.num_row_groups):
        print(f"\nМетаданные {column_name}, Row Group {index}:")
        print(metadata.row_group(index).column(column_index))


def compare_compression(table):
    results = {}
    for codec in ("SNAPPY", "ZSTD"):
        path = DATA_DIR / f"202001_{codec.lower()}.parquet"
        start = time.perf_counter()
        pq.write_table(table, path, compression=codec)
        elapsed = time.perf_counter() - start
        size = path.stat().st_size / 1024**2
        results[codec] = size
        print(f"{codec}: {size:.2f} МБ; запись {elapsed:.2f} с")
    save_compression_chart(results)


def compare_dictionary_encoding(table):
    """Сравнить размер tip_amount со словарным кодированием и без него."""
    name = "tip_amount"
    if name not in table.column_names:
        print(f"Нет колонки {name}; Dictionary Encoding пропущено.")
        return
    unique_count = len(pc.unique(table[name].combine_chunks()))
    print(f"\nУникальных значений {name}: {unique_count:,}")
    for enabled in (True, False):
        label = "dictionary" if enabled else "plain"
        path = DATA_DIR / f"dictionary_{label}.parquet"
        pq.write_table(
            table.select([name]), path, compression="SNAPPY",
            use_dictionary=enabled,
        )
        column = pq.ParquetFile(path).metadata.row_group(0).column(0)
        print(
            f"{label}: {path.stat().st_size / 1024**2:.2f} МБ; "
            f"encodings={column.encodings}; compression={column.compression}"
        )


def compare_rle_encoding(table):
    """Сравнить VendorID до и после сортировки."""
    name = "VendorID"
    if name not in table.column_names:
        raise KeyError(f"В таблице отсутствует колонка {name}.")
    original = table[name].combine_chunks()
    indices = pc.sort_indices(original)
    ordered = pc.take(original, indices)
    comparison = pa.Table.from_arrays(
        [original, ordered], names=["unordered", "ordered"]
    )
    path = DATA_DIR / "vendor_id_rle_comparison.parquet"
    pq.write_table(comparison, path, compression="SNAPPY")
    metadata = pq.ParquetFile(path).metadata.row_group(0)
    sizes = []
    for index, label in enumerate(("unordered", "ordered")):
        column = metadata.column(index)
        sizes.append(column.total_compressed_size)
        print(
            f"{label}: {column.total_compressed_size:,} байт; "
            f"encodings={column.encodings}; compression={column.compression}"
        )
    print(f"Отношение размеров: {sizes[0] / max(sizes[1], 1):.2f}x")
    save_rle_chart(*sizes)


def save_compression_chart(results):
    labels = list(results)
    values = [results[label] for label in labels]
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels, values)
    plt.ylabel("Размер файла, МБ")
    plt.title("Сравнение сжатия Parquet: Snappy и ZSTD")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value, f"{value:.2f}",
                 ha="center", va="bottom")
    plt.tight_layout()
    path = IMAGES_DIR / "parquet_compression_benchmark.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print("График:", path)


def save_rle_chart(unordered, ordered):
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(["Unordered", "Ordered"], [unordered, ordered])
    plt.yscale("log")
    plt.ylabel("Размер колонки, байт (лог. шкала)")
    plt.title("Влияние сортировки VendorID на размер Parquet")
    plt.grid(axis="y", linestyle="--", alpha=0.5, which="both")
    for bar, value in zip(bars, (unordered, ordered)):
        plt.text(bar.get_x() + bar.get_width()/2, value, f"{value:,}",
                 ha="center", va="bottom")
    plt.tight_layout()
    path = IMAGES_DIR / "rle_encoding_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print("График:", path)


def main():
    prepare_directories()

    print("\n1. GITHUB FILESYSTEM И ПОИСК ZIP")
    github_fs = get_github_filesystem()
    with tempfile.TemporaryDirectory() as temp_dir:
        archives = copy_github_archives(github_fs, Path(temp_dir))
        describe_csv_files_in_archives(archives)
        local_archive = archives[0][1]

        print("\n2. URL CHAINING")
        demonstrate_url_chaining(local_archive)
        demonstrate_github_url_chaining()

        print("\n3. LOCAL FILESYSTEM И PYARROW")
        demonstrate_local_filesystem(local_archive)
        demonstrate_pyarrow_integration(local_archive)

    print("\n4. CSV -> PARQUET")
    table = convert_csv_to_parquet()

    print("\n5. МЕТАДАННЫЕ PARQUET")
    inspect_parquet_metadata(PARQUET_FILE)

    print("\n6. СЖАТИЕ И КОДИРОВАНИЕ")
    compare_compression(table)
    compare_dictionary_encoding(table)
    compare_rle_encoding(table)

    print("\nРабота завершена.")


if __name__ == "__main__":
    main()
