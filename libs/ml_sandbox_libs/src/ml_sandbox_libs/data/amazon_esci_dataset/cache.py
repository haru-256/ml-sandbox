from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import polars as pl
from loguru import logger

from .common import AmazonESCITables, load_amazon_esci
from .download import ESCI_REVISION, download_amazon_esci

# Increment when the output schema or preprocessing changes.
_CACHE_VERSION = "v3"


def prepare_amazon_esci(data_dir: str | Path, *, refresh: bool = False) -> AmazonESCITables:
    """Reuse the Japanese large tables or build them from verified official files.

    Args:
        data_dir: Directory for the original Parquet files and processed cache.
        refresh: Rebuild the tables even if a readable cache exists.

    Returns:
        Products, queries and judgments from the same preprocessing run.

    Raises:
        OSError: Downloading or storing the dataset failed.
        http.client.HTTPException: The download response was invalid or incomplete.
        ValueError: The official files failed checksum or data validation.
        pl.exceptions.PolarsError: Processing the original files or writing Parquet failed.
    """
    root = Path(data_dir)
    cache = root / "processed" / ESCI_REVISION / "jp" / "large" / f"{_CACHE_VERSION}.zip"
    if not refresh and cache.is_file():
        try:
            with ZipFile(cache) as archive:
                # Our writer uses ASCII names and stored entries with no ZIP flags.
                if any(
                    entry.flag_bits or entry.compress_type != ZIP_STORED
                    for entry in archive.infolist()
                ):
                    raise BadZipFile("Expected unencrypted, stored Parquet files")
                return AmazonESCITables(
                    products=pl.read_parquet(archive.read("products.parquet")),
                    queries=pl.read_parquet(archive.read("queries.parquet")),
                    judgments=pl.read_parquet(archive.read("judgments.parquet")),
                )
        # Invalid ZIP offsets can also trigger seek errors while reading an entry.
        except (
            BadZipFile,
            KeyError,
            OSError,
            ValueError,
            NotImplementedError,
            pl.exceptions.PolarsError,
        ) as error:
            logger.warning("Rebuilding unreadable ESCI cache {}: {}", cache, error)

    tables = load_amazon_esci(download_amazon_esci(root))
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Publish all three Parquet files together. ZIP_STORED avoids recompressing Parquet.
    with NamedTemporaryFile(dir=cache.parent, delete_on_close=False) as temp:
        with ZipFile(temp, "w") as archive:
            for name, frame in vars(tables).items():
                buffer = BytesIO()
                frame.write_parquet(buffer)
                archive.writestr(f"{name}.parquet", buffer.getvalue())
        temp.close()
        Path(temp.name).replace(cache)
    return tables
