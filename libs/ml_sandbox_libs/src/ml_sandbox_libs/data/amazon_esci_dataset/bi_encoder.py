from typing import Literal, NamedTuple

import polars as pl
from torch.utils.data import Dataset

from .common import AmazonESCITables


class AmazonESCIBiEncoderItem(NamedTuple):
    """One exact match with identifiers and separate query and product texts."""

    query_id: int
    query: str
    product_id: str
    product_title: str


class AmazonESCIBiEncoderDataset(Dataset[AmazonESCIBiEncoderItem]):
    """Positive query-product pairs from one official Japanese ESCI split."""

    def __init__(self, tables: AmazonESCITables, *, split: Literal["train", "test"]) -> None:
        """Resolve texts once, keeping all exact matches for each query.

        Args:
            tables: Validated tables returned by load_amazon_esci.
            split: Official query split to select.

        Raises:
            ValueError: The split is neither train nor test.
        """
        if split not in ("train", "test"):
            raise ValueError("Expected train or test split")

        queries = tables.queries.filter(pl.col("split") == split)
        self._pairs = (
            tables.judgments.filter(pl.col("esci_label") == "E")
            .join(queries, on="query_id", how="inner", maintain_order="left")
            .join(tables.products, on="product_id", how="inner", maintain_order="left")
            .select("query_id", "query", "product_id", "product_title")
        )

    def __len__(self) -> int:
        return self._pairs.height

    def __getitem__(self, index: int) -> AmazonESCIBiEncoderItem:
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return AmazonESCIBiEncoderItem(*self._pairs.row(index))
