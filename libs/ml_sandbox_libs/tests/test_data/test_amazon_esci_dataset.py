from pathlib import Path
from zipfile import ZipFile

import polars as pl
import pytest
from pytest_mock import MockerFixture

from ml_sandbox_libs.data.amazon_esci_dataset import cache, load_amazon_esci


@pytest.fixture
def esci_dir(tmp_path: Path) -> Path:
    pl.DataFrame(
        {
            "product_locale": ["jp", "jp", "jp", "us"],
            "product_id": ["A", "B", "C", "A"],
            "product_title": ["掃除機", "ブラシ", "未判定の商品", "Vacuum"],
            "product_description": ["コードレス式", None, None, "Cordless"],
            "product_brand": [None, "ブラシ工房", None, "US Brand"],
        }
    ).write_parquet(tmp_path / "shopping_queries_dataset_products.parquet")
    pl.DataFrame(
        {
            "product_locale": ["jp", "jp", "jp", "jp", "jp", "us"],
            "large_version": [1, 1, 1, 1, 0, 1],
            "query_id": [1, 1, 2, 2, 3, 4],
            "query": ["掃除機", "掃除機", "クリーナー", "クリーナー", "対象外", "vacuum"],
            "split": ["train", "train", "test", "test", "test", "test"],
            "product_id": ["A", "B", "A", "B", "C", "A"],
            "esci_label": ["E", "C", "S", "I", "E", "E"],
        }
    ).write_parquet(tmp_path / "shopping_queries_dataset_examples.parquet")
    return tmp_path


def test_load_japanese_catalog_and_large_judgments(esci_dir: Path) -> None:
    tables = load_amazon_esci(esci_dir)

    assert tables.products.sort("product_id").rows() == [
        ("A", "掃除機", "コードレス式", None),
        ("B", "ブラシ", None, "ブラシ工房"),
        ("C", "未判定の商品", None, None),
    ]
    assert tables.queries.sort("query_id").rows() == [
        (1, "掃除機", "train"),
        (2, "クリーナー", "test"),
    ]
    assert tables.judgments.sort("query_id", "product_id").rows() == [
        (1, "A", "E"),
        (1, "B", "C"),
        (2, "A", "S"),
        (2, "B", "I"),
    ]


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("split", "test", "Inconsistent"),
        ("large_version", None, "large_version"),
        ("query", "別の検索語", "Inconsistent"),
        ("product_id", "A", "Duplicate query_id"),
        ("product_id", "missing", "unknown Japanese product_id"),
        ("esci_label", "X", "Unexpected esci_label"),
        ("esci_label", None, "null"),
    ],
)
def test_reject_invalid_judgment(
    esci_dir: Path, column: str, value: str | None, error: str
) -> None:
    path = esci_dir / "shopping_queries_dataset_examples.parquet"
    examples = pl.read_parquet(path)
    examples[1, column] = value
    examples.write_parquet(path)

    with pytest.raises(ValueError, match=error):
        load_amazon_esci(esci_dir)


@pytest.mark.parametrize("column", ["product_id", "product_title"])
def test_reject_missing_required_product_field(esci_dir: Path, column: str) -> None:
    path = esci_dir / "shopping_queries_dataset_products.parquet"
    products = pl.read_parquet(path)
    products[0, column] = None
    products.write_parquet(path)

    with pytest.raises(ValueError, match="null"):
        load_amazon_esci(esci_dir)


def test_reject_duplicate_japanese_product(esci_dir: Path) -> None:
    path = esci_dir / "shopping_queries_dataset_products.parquet"
    products = pl.read_parquet(path)
    products.vstack(products.head(1)).write_parquet(path)

    with pytest.raises(ValueError, match="Duplicate Japanese product_id"):
        load_amazon_esci(esci_dir)


def test_cache_reuse_without_originals(esci_dir: Path, mocker: MockerFixture) -> None:
    download = mocker.patch.object(cache, "download_amazon_esci", return_value=esci_dir)
    original = cache.prepare_amazon_esci(esci_dir)
    for path in esci_dir.glob("*.parquet"):
        path.unlink()

    loaded = cache.prepare_amazon_esci(esci_dir)
    download.assert_called_once_with(esci_dir)
    assert loaded.products.equals(original.products)
    assert loaded.queries.equals(original.queries)
    assert loaded.judgments.equals(original.judgments)


def test_refresh_replaces_cache_only_after_success(esci_dir: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(cache, "download_amazon_esci", return_value=esci_dir)
    original = cache.prepare_amazon_esci(esci_dir)
    products = esci_dir / "shopping_queries_dataset_products.parquet"
    pl.read_parquet(products).with_columns(product_title=pl.lit("更新済み")).write_parquet(products)

    write = mocker.patch.object(pl.DataFrame, "write_parquet", side_effect=OSError("disk full"))
    with pytest.raises(OSError, match="disk full"):
        cache.prepare_amazon_esci(esci_dir, refresh=True)
    mocker.stop(write)
    assert cache.prepare_amazon_esci(esci_dir).products.equals(original.products)

    refreshed = cache.prepare_amazon_esci(esci_dir, refresh=True)
    assert refreshed.products["product_title"].to_list() == ["更新済み"] * 3
    assert cache.prepare_amazon_esci(esci_dir).products.equals(refreshed.products)


@pytest.mark.parametrize(
    "damage",
    [
        "truncated",
        "missing_table",
        "encryption_flag",
        "patched_data",
        "compression_method",
        "invalid_offset",
    ],
)
def test_rebuild_invalid_cache(esci_dir: Path, mocker: MockerFixture, damage: str) -> None:
    download = mocker.patch.object(cache, "download_amazon_esci", return_value=esci_dir)
    original = cache.prepare_amazon_esci(esci_dir)
    archive = next(esci_dir.rglob("*.zip"))
    if damage == "truncated":
        archive.write_bytes(b"broken")
    elif damage == "missing_table":
        with ZipFile(archive, "w") as partial:
            partial.writestr("other", b"")
    else:
        data = bytearray(archive.read_bytes())
        directory = data.index(b"PK\x01\x02")
        # Central directory flags, compression method and local header offset.
        offset, mask = {
            "encryption_flag": (8, 1),
            "patched_data": (8, 32),
            "compression_method": (10, 1),
            "invalid_offset": (45, 128),
        }[damage]
        data[directory + offset] ^= mask
        archive.write_bytes(data)

    assert cache.prepare_amazon_esci(esci_dir).judgments.equals(original.judgments)
    assert cache.prepare_amazon_esci(esci_dir).queries.equals(original.queries)
    assert download.call_count == 2
