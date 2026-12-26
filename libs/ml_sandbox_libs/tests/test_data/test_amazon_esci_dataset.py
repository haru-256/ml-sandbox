from pathlib import Path

import polars as pl
import pytest

from ml_sandbox_libs.data.amazon_esci_dataset import load_amazon_esci


@pytest.fixture
def esci_dir(tmp_path: Path) -> Path:
    pl.DataFrame(
        {
            "product_locale": ["jp", "jp", "jp", "us"],
            "product_id": ["A", "B", "C", "A"],
            "product_title": ["掃除機", "ブラシ", "未判定の商品", "Vacuum"],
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
        ("A", "掃除機"),
        ("B", "ブラシ"),
        ("C", "未判定の商品"),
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


def test_reject_duplicate_japanese_product(esci_dir: Path) -> None:
    path = esci_dir / "shopping_queries_dataset_products.parquet"
    products = pl.read_parquet(path)
    products.vstack(products.head(1)).write_parquet(path)

    with pytest.raises(ValueError, match="Duplicate Japanese product_id"):
        load_amazon_esci(esci_dir)
