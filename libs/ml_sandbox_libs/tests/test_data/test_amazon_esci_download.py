import hashlib
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ml_sandbox_libs.data.amazon_esci_dataset import download


def test_download_reuses_verified_files_individually(tmp_path: Path, mocker: MockerFixture) -> None:
    contents = {"examples.parquet": b"examples", "products.parquet": b"products"}
    mocker.patch.object(
        download,
        "_FILES",
        {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
    )
    fetch = mocker.patch.object(
        download, "urlopen", side_effect=[BytesIO(data) for data in contents.values()]
    )

    root = download.download_amazon_esci(tmp_path / "esci")
    assert {file.name: file.read_bytes() for file in root.iterdir()} == contents
    assert fetch.call_count == 2

    fetch.reset_mock()
    download.download_amazon_esci(root)
    fetch.assert_not_called()

    (root / "products.parquet").write_bytes(b"incomplete")
    fetch.side_effect = [BytesIO(b"products")]
    download.download_amazon_esci(root)
    fetch.assert_called_once_with(f"{download._BASE_URL}/products.parquet", timeout=60)
    assert (root / "products.parquet").read_bytes() == b"products"


def test_bad_download_preserves_local_copy(tmp_path: Path, mocker: MockerFixture) -> None:
    existing = tmp_path / "shopping_queries_dataset_examples.parquet"
    existing.write_bytes(b"old")
    mocker.patch.object(download, "urlopen", return_value=BytesIO(b"truncated"))

    with pytest.raises(ValueError, match="SHA-256"):
        download.download_amazon_esci(tmp_path)

    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"old"


def test_interrupted_download_keeps_completed_file_for_retry(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    mocker.patch.object(
        download,
        "_FILES",
        {
            "first.parquet": hashlib.sha256(b"first").hexdigest(),
            "second.parquet": hashlib.sha256(b"second").hexdigest(),
        },
    )
    interrupted = mocker.MagicMock()
    interrupted.__enter__.return_value.read.side_effect = [b"partial", IncompleteRead(b"")]
    fetch = mocker.patch.object(
        download, "urlopen", side_effect=[BytesIO(b"first"), interrupted, BytesIO(b"second")]
    )

    with pytest.raises(IncompleteRead):
        download.download_amazon_esci(tmp_path)

    assert list(tmp_path.iterdir()) == [tmp_path / "first.parquet"]
    download.download_amazon_esci(tmp_path)
    assert fetch.call_count == 3
    assert (tmp_path / "second.parquet").read_bytes() == b"second"
