from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, override

import torch
from lightning.pytorch.utilities.types import LRSchedulerTypeUnion, OptimizerLRSchedulerConfig
from ml_sandbox_libs.data.amazon_reviews_dataset import AmazonReviewsSeqRecBatch
from ml_sandbox_libs.loss import ScoreLossFn
from ml_sandbox_libs.models.base import BaseModule
from ml_sandbox_libs.models.modules import MLP, DINAttention, FeatureEmbeddingDict
from ml_sandbox_libs.models.types import ActivationType, FeatureSpec, FeatureType, NormalizeType
from ml_sandbox_libs.optimizer import Optimizer
from ml_sandbox_libs.training import ExperimentMonitor, summarize_pos_neg_scores
from ml_sandbox_libs.utils.metrics import (
    RetrievalMetrics,
    create_classification_inputs,
    create_retrieval_inputs,
)
from timm.scheduler.cosine_lr import CosineLRScheduler
from torchinfo import ModelStatistics, summary
from torchmetrics.classification import BinaryAccuracy

from .base import RankingModelBase


class DIN(RankingModelBase):
    """Deep Interest Network (DIN) for click-through rate prediction.

    DIN uses target-aware attention to derive a user-interest representation from
    item and category histories, then feeds the attended representation to a final
    prediction MLP.

    Architecture:
        1. Separate embeddings encode item and category histories plus the target.
        2. DIN attention computes target-aware weights over historical behaviors.
        3. Weighted history representations are concatenated with target-side features.
        4. A final DNN produces the ranking logit.

    Key characteristics:
        - Target-aware adaptive user-interest modeling
        - Joint handling of item and category feature sequences
        - Configurable normalization and dropout for attention and DNN blocks

    Reference: Zhou et al. (2018) "Deep Interest Network for Click-Through Rate Prediction",
               https://arxiv.org/abs/1706.06978

    Note:
        Both item_pad_idx and category_pad_idx must be the same value due to the
        current implementation constraint that ensures consistent padding handling.
    """

    def __init__(
        self,
        num_items: int,
        num_categories: int,
        feature_embedding_dims: int,
        din_hidden_dims: list[int],
        dnn_hidden_dims: list[int],
        din_activation: ActivationType | None = None,
        din_normalize: NormalizeType | None = None,
        din_dropout: float = 0.0,
        din_use_softmax: bool = False,
        dnn_activation: ActivationType | None = None,
        dnn_normalize: NormalizeType | None = None,
        dnn_dropout: float = 0.0,
        item_pad_idx: int = 0,
        category_pad_idx: int = 0,
    ) -> None:
        """Initialize DIN model.

        Args:
            num_items: Number of items in the dataset
            num_categories: Number of categories in the dataset
            feature_embedding_dims: Embedding dimension for categorical features
            din_hidden_dims: List of hidden layer sizes for DIN attention MLP
            din_activation: Activation function type for DIN attention layers
            din_normalize: Normalization type for DIN attention layers
            din_dropout: Dropout probability for the DIN attention components
            din_use_softmax: Whether to normalize DIN attention weights with softmax
            dnn_hidden_dims: List of hidden layer sizes for final prediction MLP
            dnn_activation: Activation function type for final prediction MLP layers
            dnn_normalize: Normalization type for MLP layers (batch norm, layer norm, or None)
            dnn_dropout: Dropout probability for the DNN components
            item_pad_idx: Padding index for item features (default: 0)
            category_pad_idx: Padding index for category features (default: 0)

        Raises:
            ValueError: If item_pad_idx and category_pad_idx are not equal (implementation constraint)
        """
        super().__init__()

        if item_pad_idx != category_pad_idx:
            raise ValueError("item_pad_idx and category_pad_idx must be same")
        pad_idx = item_pad_idx

        self.feature_map = {
            "item_id_history": FeatureSpec(
                type_=FeatureType.CATEGORICAL_SEQUENCE,
                embedding_dims=feature_embedding_dims,
                num_ids=num_items,
                padding_idx=pad_idx,
                group_key="item_id",
            ),
            "category_id_history": FeatureSpec(
                type_=FeatureType.CATEGORICAL_SEQUENCE,
                embedding_dims=feature_embedding_dims,
                num_ids=num_categories,
                padding_idx=pad_idx,
                group_key="category_id",
            ),
            "target_item_id": FeatureSpec(
                type_=FeatureType.CATEGORICAL,
                embedding_dims=feature_embedding_dims,
                num_ids=num_items,
                padding_idx=pad_idx,
                group_key="item_id",
            ),
            "target_category_id": FeatureSpec(
                type_=FeatureType.CATEGORICAL,
                embedding_dims=feature_embedding_dims,
                num_ids=num_categories,
                padding_idx=pad_idx,
                group_key="category_id",
            ),
        }
        self.target_fields = ("target_item_id", "target_category_id")
        self.sequence_fields = ("item_id_history", "category_id_history")

        for field_tuple in (self.target_fields, self.sequence_fields):
            for field_name in field_tuple:
                if field_name not in self.feature_map:
                    raise ValueError(f"Field '{field_name}' not found in feature_map")

        self.embedding_layer = FeatureEmbeddingDict(self.feature_map)
        self.attention_layer = DINAttention(
            input_dims=feature_embedding_dims * len(self.target_fields),
            hidden_dims=din_hidden_dims,
            hidden_activation=din_activation,
            hidden_normalize=din_normalize,
            hidden_dropout=din_dropout,
            use_softmax=din_use_softmax,
        )
        self.dnn_layer = MLP(
            in_features=self.embedding_layer.output_dims,
            hidden_features_list=dnn_hidden_dims,
            out_features=1,
            hidden_dropout=dnn_dropout,
            hidden_normalize=dnn_normalize,
            hidden_activation=dnn_activation,
            out_dropout=0,
            out_normalize=None,
            out_activation=None,
        )

    @override
    def predict_logits(
        self,
        item_id_history: torch.Tensor,
        category_id_history: torch.Tensor,
        target_item_ids: torch.Tensor,
        target_category_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict raw logits for target items.

        Processes the input through the DIN architecture:
        1. Embeds all categorical features (items and categories)
        2. Computes target-aware attention weights for historical sequences
        3. Aggregates attended embeddings and processes through final MLP

        Args:
            item_id_history: Item history tensor of shape (batch_size, seq_len)
            category_id_history: Category history tensor of shape (batch_size, seq_len)
            target_item_ids: Target item IDs tensor of shape (batch_size,)
            target_category_ids: Target category IDs tensor of shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits of shape (batch_size,)

        Note:
            The attention mechanism uses both item and category features
            to compute target-aware weights for the historical sequences.
        """

        feature_dict: dict[str, torch.Tensor] = OrderedDict()
        feature_dict["item_id_history"] = item_id_history
        feature_dict["category_id_history"] = category_id_history
        feature_dict["target_item_id"] = target_item_ids
        feature_dict["target_category_id"] = target_category_ids

        # DIN attention pooling for the target/history field pair
        feature_emb_dict: OrderedDict[str, torch.Tensor] = self.embedding_layer(feature_dict)

        # (B, len(target_field)*D)
        target_emb = _get_embedding(self.target_fields, feature_emb_dict)
        # (B, H, len(sequence_field)*D)
        sequence_emb = _get_embedding(self.sequence_fields, feature_emb_dict)
        rep_sequence_field = self.sequence_fields[0]
        padding_mask = (
            feature_dict[rep_sequence_field] != self.feature_map[rep_sequence_field].padding_idx
        )
        # (B, len(target_field)*D)
        pooling_emb = self.attention_layer(target_emb, sequence_emb, padding_mask=padding_mask)
        # update pooled embedding
        # NOTE: split and assign to each field in sequence_fields. Attentionはitem-idとcategory-idの両方を考慮してweightを計算しpoolingするが、embeddingはそれぞれ別々に扱う
        for field, field_emb in zip(
            self.sequence_fields,
            pooling_emb.split(self.feature_map[rep_sequence_field].embedding_dims, dim=-1),
            strict=True,
        ):
            feature_emb_dict[field] = field_emb
        # (B, D * num_features)
        embs = torch.cat(list(feature_emb_dict.values()), dim=-1)

        # DNN layer
        logits = self.dnn_layer(embs).squeeze(-1)  # (B,)

        return logits

    @override
    def forward(
        self,
        item_id_history: torch.Tensor,
        category_id_history: torch.Tensor,
        target_item_ids: torch.Tensor,
        target_category_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run the default forward pass via the logit prediction path.

        Args:
            item_id_history: Item history tensor of shape (batch_size, seq_len)
            category_id_history: Category history tensor of shape (batch_size, seq_len)
            target_item_ids: Target item IDs tensor of shape (batch_size,)
            target_category_ids: Target category IDs tensor of shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits of shape (batch_size,)
        """
        return self.predict_logits(
            item_id_history=item_id_history,
            category_id_history=category_id_history,
            target_item_ids=target_item_ids,
            target_category_ids=target_category_ids,
        )


def _get_embedding(
    field: Sequence[str] | str, feature_emb_dict: OrderedDict[str, torch.Tensor]
) -> torch.Tensor:
    if isinstance(field, str):
        return feature_emb_dict[field]
    else:
        emb_list = [feature_emb_dict[f] for f in field]
        return torch.cat(emb_list, dim=-1)


class DINModule(BaseModule):
    """PyTorch Lightning module wrapper for DIN (Deep Interest Network).

    This module provides a complete training and evaluation framework for the DIN model
    using PyTorch Lightning. It handles the training loop, validation, optimizer configuration,
    and metrics computation for click-through rate prediction tasks.

    The module uses negative sampling during training and evaluation, computing:
    - Binary cross-entropy loss for training
    - Classification metrics (accuracy) for performance monitoring
    - Ranking metrics (hit rate, NDCG) for recommendation quality assessment

    Key features:
    - Automatic optimization with AdamW and optional cosine learning rate scheduling
    - Comprehensive logging of training and validation metrics
    - Support for top-k evaluation metrics with customizable k value
    - Model summary generation for architecture inspection
    - Built-in support for different normalization strategies
    """

    def __init__(
        self,
        num_items: int,
        num_categories: int,
        feature_embedding_dims: int,
        # din activation unit
        din_hidden_dims: list[int],
        # dnn
        dnn_hidden_dims: list[int],
        max_seq_len: int,
        item_pad_idx: int,
        category_pad_idx: int,
        eval_top_k: int,
        optimizer: Optimizer,
        loss_fn: ScoreLossFn,
        # optional configs with sensible defaults
        din_activation: ActivationType | None = None,
        din_normalize: NormalizeType | None = None,
        din_dropout: float = 0.0,
        din_use_softmax: bool = False,
        dnn_activation: ActivationType | None = None,
        dnn_normalize: NormalizeType | None = None,
        dnn_dropout: float = 0.0,
    ) -> None:
        """Initialize the DIN Lightning module.

        Args:
            num_items: Total number of items in the dataset vocabulary.
            num_categories: Total number of categories in the dataset vocabulary.
            feature_embedding_dims: Embedding dimension for categorical features.
            din_hidden_dims: Hidden layer sizes for DIN attention MLP.
            dnn_hidden_dims: Hidden layer sizes for prediction MLP.
            max_seq_len: Maximum sequence length for item history sequences.
            item_pad_idx: Padding index used for item features.
            category_pad_idx: Padding index used for category features.
            eval_top_k: Top-k items to consider for evaluation metrics.
            optimizer: Optimizer strategy object.
            loss_fn: Loss function instance.
            din_activation: Optional activation for DIN attention MLP; default None.
            din_normalize: Optional normalization for DIN attention MLP; default None.
            din_dropout: Dropout probability for DIN attention MLP; default 0.0.
            din_use_softmax: Whether to normalize DIN attention weights with softmax.
            dnn_activation: Optional activation for prediction MLP; default None.
            dnn_normalize: Optional normalization for prediction MLP; default None.
            dnn_dropout: Dropout probability for prediction MLP; default 0.0.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer", "loss_fn"])
        self.num_items = num_items
        self.num_categories = num_categories
        self.max_seq_len = max_seq_len
        self.model = DIN(
            num_items=num_items,
            num_categories=num_categories,
            feature_embedding_dims=feature_embedding_dims,
            din_hidden_dims=din_hidden_dims,
            dnn_hidden_dims=dnn_hidden_dims,
            item_pad_idx=item_pad_idx,
            category_pad_idx=category_pad_idx,
            din_activation=din_activation,
            din_normalize=din_normalize,
            din_dropout=din_dropout,
            din_use_softmax=din_use_softmax,
            dnn_activation=dnn_activation,
            dnn_normalize=dnn_normalize,
            dnn_dropout=dnn_dropout,
        )
        self.loss_fn = loss_fn
        self.accuracy = BinaryAccuracy(threshold=0.5)
        self.retrieval_metrics = RetrievalMetrics(top_k=eval_top_k)
        self.optimizer = optimizer
        self.monitor = ExperimentMonitor(self)

    @override
    def forward(
        self,
        item_history: torch.Tensor,
        category_history: torch.Tensor,
        target_item_ids: torch.Tensor,
        target_category_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through the DIN model.

        Args:
            item_history: Tensor of item IDs representing user's interaction history,
                shape (batch_size, seq_len)
            category_history: Tensor of category IDs representing user's category history,
                shape (batch_size, seq_len)
            target_item_ids: Tensor of target item IDs to predict scores for,
                shape (batch_size,)
            target_category_ids: Tensor of target category IDs to predict scores for,
                shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits for each target item, shape (batch_size,)
                Higher values indicate stronger recommendation confidence
        """
        return self.model.predict_logits(
            item_id_history=item_history,
            category_id_history=category_history,
            target_item_ids=target_item_ids,
            target_category_ids=target_category_ids,
        )

    def _predict_logits(
        self,
        item_history: torch.Tensor,
        category_history: torch.Tensor,
        pos_item_ids: torch.Tensor,
        pos_category_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        neg_category_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict positive and negative logits from tensors.

        Args:
            item_history: Item history tensor of shape (B, L).
            category_history: Category history tensor of shape (B, L).
            pos_item_ids: Positive item IDs tensor of shape (B,).
            pos_category_ids: Positive category IDs tensor of shape (B,).
            neg_item_ids: Negative item IDs tensor of shape (B, N).
            neg_category_ids: Negative category IDs tensor of shape (B, N).

        Returns:
            Tuple of positive and negative logits with shapes (B, 1) and (B, N).
        """
        neg_sample_size = neg_item_ids.size(1)

        pos_logits = self.forward(
            item_history=item_history,
            category_history=category_history,
            target_item_ids=pos_item_ids,
            target_category_ids=pos_category_ids,
        )
        pos_logits = pos_logits.view(-1, 1)  # (B, 1)
        # (B * neg_sample_size,)
        neg_logits = self.forward(
            item_history=torch.repeat_interleave(item_history, repeats=neg_sample_size, dim=0),
            category_history=torch.repeat_interleave(
                category_history, repeats=neg_sample_size, dim=0
            ),
            target_item_ids=torch.flatten(neg_item_ids, start_dim=0),
            target_category_ids=torch.flatten(neg_category_ids, start_dim=0),
        )
        neg_logits = neg_logits.view(-1, neg_sample_size)  # (B, neg_sample_size)

        return pos_logits, neg_logits

    @override
    def training_step(self, batch: AmazonReviewsSeqRecBatch, batch_idx: int) -> torch.Tensor:
        """Execute a single training step.

        Performs forward pass on positive and negative samples, computes binary cross-entropy
        loss, and logs training metrics including loss, accuracy, and logit statistics.

        Args:
            batch: Training batch containing item history, positive items, and negative samples
            batch_idx: Index of the current batch within the epoch

        Returns:
            torch.Tensor: Computed loss value for backpropagation
        """
        pos_logits, neg_logits = self._predict_logits(
            item_history=batch.item_history,
            category_history=batch.category_history,
            pos_item_ids=batch.pos_item_index,
            pos_category_ids=batch.pos_category_index,
            neg_item_ids=batch.neg_item_indexes,
            neg_category_ids=batch.neg_category_indexes,
        )

        logits, labels = create_classification_inputs(pos_logits, neg_logits)
        loss: torch.Tensor = self.loss_fn(pos_logits, neg_logits)
        self.accuracy(logits, labels)

        self.monitor.logging_step(
            {
                "loss": loss.item(),
                **summarize_pos_neg_scores(pos_logits, neg_logits),
                "accuracy": self.accuracy,
            },
            stage="train",
            batch_idx=batch_idx,
        )

        return loss

    @override
    def validation_step(self, batch: AmazonReviewsSeqRecBatch, batch_idx: int) -> torch.Tensor:
        """Execute a single validation step.

        Performs forward pass on validation data, computes classification loss and accuracy,
        as well as ranking metrics (hit rate and NDCG). Logs comprehensive validation metrics.

        Args:
            batch: Validation batch containing item history, positive items, and negative samples
            batch_idx: Index of the current batch within the validation epoch

        Returns:
            torch.Tensor: Computed validation loss
        """
        pos_logits, neg_logits = self._predict_logits(
            item_history=batch.item_history,
            category_history=batch.category_history,
            pos_item_ids=batch.pos_item_index,
            pos_category_ids=batch.pos_category_index,
            neg_item_ids=batch.neg_item_indexes,
            neg_category_ids=batch.neg_category_indexes,
        )

        # calc loss, accuracy
        # To prevent the loss from being dominated by a large number of negative samples,
        # we calculate classification metrics using only one negative sample per positive sample.
        # All samples are used for the ranking metrics.
        _pos_logits, _neg_logits = pos_logits[:, 0:1], neg_logits[:, 0:1]
        logits, labels = create_classification_inputs(_pos_logits, _neg_logits)
        loss: torch.Tensor = self.loss_fn(pos_logits, neg_logits)
        self.accuracy(logits, labels)

        # calc ranking metrics
        scores, target, _ = create_retrieval_inputs(pos_logits, neg_logits)
        self.retrieval_metrics.update(scores, target)

        self.monitor.logging_step(
            {
                "loss": loss.item(),
                **summarize_pos_neg_scores(pos_logits, neg_logits),
                "accuracy": self.accuracy,
                **self.retrieval_metrics.metric_dict(),
            },
            stage="val",
            batch_idx=batch_idx,
        )

        return loss

    @override
    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Configures the optimizer and optional learning rate scheduler.

        Returns:
            A dictionary or a tuple containing the optimizer and optionally
            the learning rate scheduler configuration.

        """
        return self.optimizer.configure_optimizers(self.model.parameters())

    @override
    def lr_scheduler_step(
        self, scheduler: LRSchedulerTypeUnion | CosineLRScheduler, metric: Any | None
    ) -> None:
        """Advance the learning rate scheduler step.

        Custom scheduler step implementation for CosineLRScheduler, which doesn't inherit
        from torch.optim.lr_scheduler.LRScheduler. Supports both epoch-based and step-based
        scheduling based on the configured step_unit.

        Args:
            scheduler: The CosineLRScheduler instance to advance
            metric: Optional metric value (unused for cosine scheduling)

        Raises:
            ValueError: If the configured step_unit is not 'epoch' or 'step'
        """
        self.optimizer.lr_scheduler_step(scheduler, metric, self.current_epoch, self.global_step)

    def summary(
        self,
        batch_size: int = 2,
        depth: int = 5,
        verbose: int = 0,
    ) -> ModelStatistics:
        """Generate and return model architecture summary.

        Creates a detailed summary of the DLRM model architecture including layer
        information, parameter counts, and computational requirements using torchinfo.

        Args:
            batch_size: Batch size to use for the summary computation. Defaults to 2.
            depth: Maximum depth of nested modules to display (default: 4)
            verbose: Verbosity level for the summary output (default: 0)

        Returns:
            ModelStatistics: Detailed model statistics including parameter counts,
                memory usage, and computational complexity

        Note:
            The summary uses randomly generated input tensors with the specified
            batch_size and the module's configured max_seq_len and num_items.
        """
        item_history = torch.randint(
            0,
            self.num_items,
            (batch_size, self.max_seq_len),
            dtype=torch.long,
        )
        category_history = torch.randint(
            0,
            self.num_categories,  # Use correct vocabulary size for categories
            (batch_size, self.max_seq_len),
            dtype=torch.long,
        )
        target_item_ids = torch.randint(0, self.num_items, (batch_size,), dtype=torch.long)
        target_category_ids = torch.randint(0, self.num_categories, (batch_size,), dtype=torch.long)
        return summary(
            self.model,
            input_data={
                "item_id_history": item_history,
                "category_id_history": category_history,
                "target_item_ids": target_item_ids,
                "target_category_ids": target_category_ids,
            },
            depth=depth,
            verbose=verbose,
            device="cpu",
        )
