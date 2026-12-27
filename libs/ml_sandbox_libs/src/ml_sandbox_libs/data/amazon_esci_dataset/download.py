import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ESCI_REVISION = "7916cdf6ab75a462e77f20ab40428a10923998d5"
_BASE_URL = f"https://media.githubusercontent.com/media/amazon-science/esci-data/{ESCI_REVISION}/shopping_queries_dataset"
_FILES = {
    "shopping_queries_dataset_examples.parquet": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    "shopping_queries_dataset_products.parquet": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}


def download_amazon_esci(data_dir: str | Path) -> Path:
    """Download the original Amazon ESCI Parquet files, reusing verified local copies.

    Args:
        data_dir: Directory for the two official Parquet files, created if needed.

    Returns:
        Directory ready to pass to load_amazon_esci.

    Raises:
        OSError: A network or filesystem operation failed.
        http.client.HTTPException: The server returned an invalid or incomplete response.
        ValueError: A downloaded file does not match the pinned Git LFS SHA-256.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in _FILES.items():
        target = root / name
        if target.is_file():
            with target.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == checksum:
                    continue

        digest = hashlib.sha256()
        with NamedTemporaryFile(dir=root, delete_on_close=False) as temp:
            with urlopen(f"{_BASE_URL}/{name}", timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    temp.write(chunk)
            if digest.hexdigest() != checksum:
                raise ValueError(f"SHA-256 mismatch for {name}")
            temp.close()
            Path(temp.name).replace(target)
    return root
