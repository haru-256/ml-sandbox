import polars as pl
import pytest
from torch.utils.data import DataLoader

from ml_sandbox_libs.data.amazon_esci_dataset import (
    AmazonESCIBiEncoderDataset,
    AmazonESCIBiEncoderItem,
    AmazonESCITables,
)


@pytest.fixture
def tables() -> AmazonESCITables:
    return AmazonESCITables(
        products=pl.DataFrame(
            {
                "product_id": ["A", "B", "C", "D"],
                "product_title": ["掃除機A", "掃除機B", "ブラシ", "カメラ"],
            }
        ),
        queries=pl.DataFrame(
            {
                "query_id": [1, 2, 3],
                "query": ["掃除機", "カメラ", "クリーナー"],
                "split": ["train", "train", "test"],
            }
        ),
        judgments=pl.DataFrame(
            {
                "query_id": [1, 3, 1, 1, 2, 1, 2],
                "product_id": ["B", "A", "C", "A", "B", "D", "D"],
                "esci_label": ["E", "E", "C", "E", "S", "I", "E"],
            }
        ),
    )


def test_exact_pairs_preserve_judgment_order_and_query_split(tables: AmazonESCITables) -> None:
    train = AmazonESCIBiEncoderDataset(tables, split="train")
    test = AmazonESCIBiEncoderDataset(tables, split="test")

    assert [train[i] for i in range(len(train))] == [
        AmazonESCIBiEncoderItem(1, "掃除機", "B", "掃除機B"),
        AmazonESCIBiEncoderItem(1, "掃除機", "A", "掃除機A"),
        AmazonESCIBiEncoderItem(2, "カメラ", "D", "カメラ"),
    ]
    assert len(test) == 1
    assert test[0] == AmazonESCIBiEncoderItem(3, "クリーナー", "A", "掃除機A")
    with pytest.raises(IndexError):
        test[1]


def test_reject_unknown_split(tables: AmazonESCITables) -> None:
    with pytest.raises(ValueError, match="split"):
        AmazonESCIBiEncoderDataset(tables, split="validation")  # ty: ignore[invalid-argument-type]


def test_default_dataloader_keeps_ids_and_texts_aligned(tables: AmazonESCITables) -> None:
    dataset = AmazonESCIBiEncoderDataset(tables, split="train")
    first, last = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)

    assert first.query_id.tolist() == [1, 1]
    assert first.query == ("掃除機", "掃除機")
    assert first.product_id == ("B", "A")
    assert first.product_title == ("掃除機B", "掃除機A")
    assert last.query_id.tolist() == [2]
    assert last.query == ("カメラ",)
    assert last.product_id == ("D",)
    assert last.product_title == ("カメラ",)
