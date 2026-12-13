from collections import OrderedDict
from typing import Any, Literal, override

import torch
from lightning.pytorch.utilities.types import LRSchedulerTypeUnion, OptimizerLRSchedulerConfig
from ml_sandbox_libs.data.amazon_reviews_dataset import AmazonReviewsSeqRecBatch
from ml_sandbox_libs.loss import ScoreLossFn
from ml_sandbox_libs.models.base import BaseModule
from ml_sandbox_libs.models.modules import MLP, BehaviorEncoder, FeatureEmbeddingDict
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
from .modules.interaction import SecondOrderInteraction


class DLRM(RankingModelBase):
    """Deep Learning Recommendation Model (DLRM) for recommendation systems.

    DLRM separates feature encoding from feature interaction: embeddings are
    constructed first, pairwise interactions are computed next, and a top MLP
    produces the final prediction. In this project, the current implementation
    focuses on sparse recommendation features.

    Architecture:
        1. Feature embeddings encode sparse recommendation inputs.
        2. Optional dense-side processing is represented through the bottom MLP path.
        3. Second-order interaction layers compute pairwise feature interactions.
        4. A top MLP maps the combined interaction features to the final logit.

    Key characteristics:
        - Clear separation between feature encoding and interaction modeling
        - Pairwise interaction modeling tailored to recommendation features
        - Sparse-feature-first configuration for the current project setup

    Reference:
        Naumov et al. "Deep Learning Recommendation Model for Personalization and Recommendation Systems"
        https://arxiv.org/abs/1906.00091
    """

    def __init__(
        self,
        num_items: int,
        feature_embedding_dims: int,
        dense_hidden_features_list: list[int],
        top_hidden_features_list: list[int],
        behavior_encoder_type: Literal["mean", "din_attention"] = "mean",
        behavior_din_hidden_dims: list[int] | None = None,
        behavior_din_activation: ActivationType | None = ActivationType.DICE,
        behavior_din_normalize: NormalizeType | None = None,
        behavior_din_dropout: float = 0.0,
        behavior_din_use_softmax: bool = False,
        dense_activation: ActivationType | None = None,
        dense_normalize: NormalizeType | None = None,
        dense_dropout: float = 0.0,
        top_activation: ActivationType | None = None,
        top_normalize: NormalizeType | None = None,
        top_dropout: float = 0.0,
        item_pad_idx: int = 0,
    ) -> None:
        """Initialize DLRM model.

        Args:
            num_items: Number of items in the dataset.
            feature_embedding_dims: Embedding dimension for categorical features.
            dense_hidden_features_list: Hidden sizes for dense-feature MLP (if used).
            top_hidden_features_list: Hidden sizes for the top prediction MLP.
            behavior_encoder_type: History aggregation method. Either ``"mean"``
                or ``"din_attention"``. Defaults to ``"mean"``.
            behavior_din_hidden_dims: Hidden layer sizes for DIN attention used by
                ``behavior_encoder_type="din_attention"``. Defaults to [] when omitted.
            behavior_din_activation: Activation for DIN attention hidden layers.
                Defaults to ``ActivationType.DICE``.
            behavior_din_normalize: Normalization for DIN attention hidden layers.
                Defaults to None.
            behavior_din_dropout: Dropout probability for DIN attention hidden layers.
                Defaults to 0.0.
            behavior_din_use_softmax: Whether to normalize DIN attention weights with
                softmax. Defaults to False.
            dense_activation: Optional activation for dense MLP; default None.
            dense_normalize: Optional normalization for dense MLP; default None.
            dense_dropout: Dropout probability for dense MLP; default 0.0.
            top_activation: Optional activation for top MLP; default None.
            top_normalize: Optional normalization for top MLP; default None.
            top_dropout: Dropout probability for top MLP; default 0.0.
            item_pad_idx: Padding index for categorical features; default 0.

        Note:
            Currently only sparse features are used (last_item_id and target_item_id).
            Dense features support is implemented but not actively used.
        """
        super().__init__()
        self.item_pad_idx = item_pad_idx
        self.sparse_feature_map = {
            "item_id_history": FeatureSpec(
                type_=FeatureType.CATEGORICAL_SEQUENCE,
                embedding_dims=feature_embedding_dims,
                num_ids=num_items,
                padding_idx=item_pad_idx,
                group_key="item_id",
            ),
            "target_item_id": FeatureSpec(
                type_=FeatureType.CATEGORICAL,
                embedding_dims=feature_embedding_dims,
                num_ids=num_items,
                padding_idx=item_pad_idx,
                group_key="item_id",
            ),
        }
        self.dense_feature_map: dict[str, FeatureSpec] = {}

        # NOTE: DLRMはsparse feature(categorical feature)のみをembeddingし、dense featureはMLPでembeddingする
        self.sparse_embedding_layer = FeatureEmbeddingDict(self.sparse_feature_map)
        self.behavior_encoder = BehaviorEncoder(
            input_dims=feature_embedding_dims,
            encoder_type=behavior_encoder_type,
            attention_hidden_dims=behavior_din_hidden_dims,
            attention_hidden_activation=behavior_din_activation,
            attention_hidden_normalize=behavior_din_normalize,
            attention_hidden_dropout=behavior_din_dropout,
            attention_use_softmax=behavior_din_use_softmax,
        )
        if len(self.dense_feature_map) > 0:
            self.dense_embedding_layer = MLP(
                in_features=len(self.dense_feature_map),
                hidden_features_list=dense_hidden_features_list,
                out_features=feature_embedding_dims,
                hidden_activation=dense_activation,
                hidden_normalize=dense_normalize,
                hidden_dropout=dense_dropout,
                out_activation=None,
                out_normalize=dense_normalize,
                out_dropout=0,
            )

        self.interaction_layer = SecondOrderInteraction(
            num_fields=len(self.sparse_feature_map) + len(self.dense_feature_map),
            output_type="inner_product",
        )
        top_mlp_in_features = self.interaction_layer.output_dims + feature_embedding_dims * int(
            len(self.dense_feature_map) > 0
        )
        self.top_mlp = MLP(
            in_features=top_mlp_in_features,
            hidden_features_list=top_hidden_features_list,
            out_features=1,
            hidden_activation=top_activation,
            hidden_normalize=top_normalize,
            hidden_dropout=top_dropout,
            out_activation=None,
            out_normalize=None,
            out_dropout=0,
        )

    @override
    def predict_logits(
        self,
        item_id_history: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict raw logits for target items.

        Processes the input through the DLRM architecture:
        1. Embeds sparse categorical features (item_id_history, target_item_id)
        2. Aggregates history into a behavior embedding
        2. Computes second-order feature interactions using inner product
        3. Processes interaction outputs through top MLP for final prediction

        Args:
            item_id_history: Item history tensor of shape (batch_size, seq_len)
            target_item_ids: Target item IDs tensor of shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits of shape (batch_size,)

        Note:
            Dense features are supported but not used in the current implementation.
        """

        sparse_feature_dict: dict[str, torch.Tensor] = OrderedDict()
        sparse_feature_dict["item_id_history"] = item_id_history
        sparse_feature_dict["target_item_id"] = target_item_ids
        dense_feature_dict: dict[str, torch.Tensor] = OrderedDict()

        # item_id_history: (B, H, D), target_item_id: (B, D)
        sparse_emb_dict: OrderedDict[str, torch.Tensor] = self.sparse_embedding_layer(
            sparse_feature_dict
        )
        history_emb = sparse_emb_dict["item_id_history"]
        target_emb = sparse_emb_dict["target_item_id"]
        padding_mask = item_id_history != self.item_pad_idx
        behavior_emb = self.behavior_encoder(
            target_item=target_emb,
            history_sequence=history_emb,
            padding_mask=padding_mask,
        )
        # (B, num_sparse_features, D)
        sparse_embs = torch.stack([behavior_emb, target_emb], dim=1)
        dense_embs = None
        if len(self.dense_feature_map) > 0:
            # (B, num_dense_features)
            dense_features = torch.hstack(list(dense_feature_dict.values()))
            dense_embs = self.dense_embedding_layer(dense_features)  # (B, D)
            # (B, num_sparse_features + 1, D)
            feature_embs = torch.cat([sparse_embs, dense_embs.unsqueeze(1)], dim=1)
        else:
            feature_embs = sparse_embs

        # Interaction Layer
        # (B, self.interaction_layer.output_dims)
        interaction_out = self.interaction_layer(feature_embs)

        # Top MLP Layer
        if len(self.dense_feature_map) > 0:
            assert dense_embs is not None
            # (B, self.interaction_layer.output_dims + D)
            deep_in = torch.cat([interaction_out, dense_embs], dim=1)
        else:
            # (B, self.interaction_layer.output_dims)
            deep_in = interaction_out
        deep_out = self.top_mlp(deep_in)  # (B, 1)
        logits = deep_out.squeeze(-1)  # (B,)

        return logits

    @override
    def forward(
        self,
        item_id_history: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run the default forward pass via the logit prediction path.

        Args:
            item_id_history: Item history tensor of shape (batch_size, seq_len)
            target_item_ids: Target item IDs tensor of shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits of shape (batch_size,)
        """
        return self.predict_logits(
            item_id_history=item_id_history,
            target_item_ids=target_item_ids,
        )


class DLRMModule(BaseModule):
    """PyTorch Lightning module wrapper for DLRM (Deep Learning Recommendation Model).

    This module provides a complete training and evaluation framework for the DLRM model
    using PyTorch Lightning. It handles the training loop, validation, optimizer configuration,
    and metrics computation for recommendation tasks.

    The module uses negative sampling during training and evaluation, computing:
    - Binary cross-entropy loss for training
    - Classification metrics (accuracy) for performance monitoring
    - Ranking metrics (hit rate, NDCG) for recommendation quality assessment

    Key features:
    - Automatic optimization with AdamW and optional cosine learning rate scheduling
    - Comprehensive logging of training and validation metrics
    - Support for top-k evaluation metrics
    - Model summary generation for architecture inspection
    """

    def __init__(
        self,
        num_items: int,
        feature_embedding_dims: int,
        # dense
        dense_hidden_features_list: list[int],
        # top
        top_hidden_features_list: list[int],
        max_seq_len: int,
        item_pad_idx: int,
        eval_top_k: int,
        optimizer: Optimizer,
        loss_fn: ScoreLossFn,
        behavior_encoder_type: Literal["mean", "din_attention"] = "mean",
        behavior_din_hidden_dims: list[int] | None = None,
        behavior_din_activation: ActivationType | None = ActivationType.DICE,
        behavior_din_normalize: NormalizeType | None = None,
        behavior_din_dropout: float = 0.0,
        behavior_din_use_softmax: bool = False,
        dense_activation: ActivationType | None = None,
        dense_normalize: NormalizeType | None = None,
        dense_dropout: float = 0.0,
        top_activation: ActivationType | None = None,
        top_normalize: NormalizeType | None = None,
        top_dropout: float = 0.0,
    ) -> None:
        """Initialize the DLRM Lightning module.

        Args:
            num_items: Total number of items in the dataset vocabulary.
            feature_embedding_dims: Embedding dimension for categorical features.
            dense_hidden_features_list: Hidden sizes for dense-feature MLP (if used).
            top_hidden_features_list: Hidden sizes for the top MLP.
            max_seq_len: Maximum sequence length in item history.
            item_pad_idx: Padding index used for categorical features.
            eval_top_k: Top-k for retrieval metrics.
            optimizer: Optimizer strategy object.
            loss_fn: Loss function instance.
            behavior_encoder_type: History aggregation method. Either ``"mean"``
                or ``"din_attention"``. Defaults to ``"mean"``.
            behavior_din_hidden_dims: Hidden layer sizes for DIN attention used by
                ``behavior_encoder_type="din_attention"``. Defaults to [] when omitted.
            behavior_din_activation: Activation for DIN attention hidden layers.
                Defaults to ``ActivationType.DICE``.
            behavior_din_normalize: Normalization for DIN attention hidden layers.
                Defaults to None.
            behavior_din_dropout: Dropout probability for DIN attention hidden layers.
                Defaults to 0.0.
            behavior_din_use_softmax: Whether to normalize DIN attention weights with
                softmax. Defaults to False.
            dense_activation: Optional activation for dense MLP; default None.
            dense_normalize: Optional normalization for dense MLP; default None.
            dense_dropout: Dropout probability for dense MLP; default 0.0.
            top_activation: Optional activation for top MLP; default None.
            top_normalize: Optional normalization for top MLP; default None.
            top_dropout: Dropout probability for top MLP; default 0.0.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["optimizer", "loss_fn"])
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.model = DLRM(
            num_items=num_items,
            feature_embedding_dims=feature_embedding_dims,
            dense_hidden_features_list=dense_hidden_features_list,
            top_hidden_features_list=top_hidden_features_list,
            item_pad_idx=item_pad_idx,
            behavior_encoder_type=behavior_encoder_type,
            behavior_din_hidden_dims=behavior_din_hidden_dims,
            behavior_din_activation=behavior_din_activation,
            behavior_din_normalize=behavior_din_normalize,
            behavior_din_dropout=behavior_din_dropout,
            behavior_din_use_softmax=behavior_din_use_softmax,
            dense_activation=dense_activation,
            dense_normalize=dense_normalize,
            dense_dropout=dense_dropout,
            top_activation=top_activation,
            top_normalize=top_normalize,
            top_dropout=top_dropout,
        )
        self.loss_fn = loss_fn
        self.accuracy = BinaryAccuracy(threshold=0.5)
        self.retrieval_metrics = RetrievalMetrics(top_k=eval_top_k)
        self.optimizer = optimizer
        self.monitor = ExperimentMonitor(self)

    @override
    def forward(self, item_history: torch.Tensor, target_item_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through the DLRM model.

        Computes prediction logits for given item history and target items.
        This method delegates to the underlying DLRM model's forward pass.

        Args:
            item_history: Tensor of item IDs representing user's interaction history,
                shape (batch_size, seq_len)
            target_item_ids: Tensor of target item IDs to predict scores for,
                shape (batch_size,)

        Returns:
            torch.Tensor: Prediction logits for each target item, shape (batch_size,)
                Higher values indicate stronger recommendation confidence
        """
        return self.model.predict_logits(
            item_id_history=item_history, target_item_ids=target_item_ids
        )

    def _predict_logits(
        self,
        item_history: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict positive and negative logits from tensors.

        Args:
            item_history: Item history tensor of shape (B, L).
            pos_item_ids: Positive item IDs tensor of shape (B,).
            neg_item_ids: Negative item IDs tensor of shape (B, N).

        Returns:
            Tuple of positive and negative logits with shapes (B, 1) and (B, N).
        """
        neg_sample_size = neg_item_ids.size(1)

        pos_logits = self.forward(item_history=item_history, target_item_ids=pos_item_ids)
        pos_logits = pos_logits.view(-1, 1)  # (B, 1)
        neg_logits = self.forward(
            item_history=torch.repeat_interleave(item_history, repeats=neg_sample_size, dim=0),
            target_item_ids=torch.flatten(neg_item_ids, start_dim=0),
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
            pos_item_ids=batch.pos_item_index,
            neg_item_ids=batch.neg_item_indexes,
        )

        logits, labels = create_classification_inputs(pos_logits, neg_logits)
        loss: torch.Tensor = self.loss_fn(pos_logits, neg_logits)
        accuracy: torch.Tensor = self.accuracy(logits, labels)

        self.monitor.logging_step(
            {
                "loss": loss.item(),
                **summarize_pos_neg_scores(pos_logits, neg_logits),
                "accuracy": accuracy.item(),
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
            pos_item_ids=batch.pos_item_index,
            neg_item_ids=batch.neg_item_indexes,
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
        depth: int = 4,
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
        target_item_ids = torch.randint(0, self.num_items, (batch_size,), dtype=torch.long)
        return summary(
            self.model,
            input_data={
                "item_id_history": item_history,
                "target_item_ids": target_item_ids,
            },
            depth=depth,
            verbose=verbose,
            device="cpu",
        )
