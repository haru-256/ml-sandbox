from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class AmazonESCITables:
    """Japanese catalog, queries with official splits, and observed relevance labels."""

    products: pl.DataFrame
    queries: pl.DataFrame
    judgments: pl.DataFrame


def load_amazon_esci(data_dir: str | Path) -> AmazonESCITables:
    """Load the Japanese large version of Amazon ESCI without restricting the catalog to judged products.

    Args:
        data_dir: Directory containing the official examples and products Parquet files.

    Returns:
        Japanese products with titles and nullable descriptions and brands, distinct queries and their
        splits, and labeled query-product pairs.

    Raises:
        FileNotFoundError: A required Parquet file is missing.
        pl.exceptions.PolarsError: A file cannot be decoded or a required column is missing.
        ValueError: The data is empty or contains inconsistent keys, splits, or labels.
    """
    root = Path(data_dir)
    products = (
        pl.scan_parquet(root / "shopping_queries_dataset_products.parquet")
        .filter(pl.col("product_locale") == "jp")
        .select("product_id", "product_title", "product_description", "product_brand")
        .collect()
    )
    examples = (
        pl.scan_parquet(root / "shopping_queries_dataset_examples.parquet")
        .filter(pl.col("product_locale") == "jp")
        .select("large_version", "query_id", "query", "split", "product_id", "esci_label")
        .collect()
    )
    if not examples["large_version"].is_in([0, 1]).fill_null(False).all():
        raise ValueError("Expected large_version to be 0 or 1")
    examples = examples.filter(pl.col("large_version") == 1).drop("large_version")
    queries = examples.select("query_id", "query", "split").unique(maintain_order=True)
    judgments = examples.select("query_id", "product_id", "esci_label")

    if products.is_empty() or examples.is_empty():
        raise ValueError("Expected Japanese products and large-version examples")
    required_products = products.select("product_id", "product_title")
    if any(required_products.null_count().row(0)) or any(examples.null_count().row(0)):
        raise ValueError("Required Amazon ESCI fields must not be null")
    if products["product_id"].n_unique() != products.height:
        raise ValueError("Duplicate Japanese product_id")
    if queries["query_id"].n_unique() != queries.height:
        raise ValueError("Inconsistent query text or split for the same query_id")
    if not queries["split"].is_in(["train", "test"]).all():
        raise ValueError("Expected train or test split")
    if not judgments["esci_label"].is_in(["E", "S", "C", "I"]).all():
        raise ValueError("Unexpected esci_label")
    if judgments.n_unique(["query_id", "product_id"]) != judgments.height:
        raise ValueError("Duplicate query_id and product_id pair")
    if not judgments.join(products, on="product_id", how="anti").is_empty():
        raise ValueError("Judgment references an unknown Japanese product_id")

    return AmazonESCITables(products=products, queries=queries, judgments=judgments)
