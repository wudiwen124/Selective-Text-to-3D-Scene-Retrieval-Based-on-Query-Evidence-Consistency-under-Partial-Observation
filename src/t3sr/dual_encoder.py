"""B_full 的可控 dual encoder：点云/场景塔 + 文本投影 + 对比学习。

设计要点：

1. **场景塔可插拔**。``--backend frozen_features`` 用 SceneDepict 已发布的 grid 特征
   （冻结，不训练）做一条**廉价参照**：纯 CPU 十几分钟就能跑出 full-scene R@1。
   ⚠️ 更正（2026-09-27）：这条线**不等于 RoMa**。grid 特征是 RoMa 的**输入**
   （DGCNN 提的 patch-level 特征，作者预提取、代码未发布），RoMa 自己还包含
   DAP 聚合 + 训练过的文本编码器。实测上这条件参照与本项目 harness 都停在论文里
   VSE 基线（R@1 ≈ 10–11）的水平，而 RoMa 是 29.3/42.0 —— 差的就是那两部分。
   真正的 RoMa 复现在 ``third_party/RoMa_port/``（见 ``docs/grid_feature_provenance.md``）。
   ``--backend pointnet`` 则是真的在原始点云上训练一个小型点云编码器，
   用于验证训练流程本身。
2. **文本侧统一**：冻结的 CLIP ViT-B/32 文本特征 + 可训练的投影头，
   两个 backend 共用同一套损失、评估与检查点逻辑。
3. 损失用对称 InfoNCE（一批内所有 caption 与所有场景互为负样本）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextProjection(nn.Module):
    """CLIP 文本特征 -> 场景嵌入空间。"""

    def __init__(self, in_dim: int = 512, hidden: int = 1024, out_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class MiniPointEncoder(nn.Module):
    """小型 PointNet 风格编码器，仅用于验证训练流程（不是最终 B_full 的骨干）。"""

    def __init__(self, in_dim: int = 3, hidden: int = 128, out_dim: int = 1024):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Conv1d(in_dim, hidden, 1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden * 2, 1),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden * 2, out_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, N, C) -> (B, C, N)
        x = self.point_mlp(points.transpose(1, 2))
        x = x.max(dim=-1).values
        return F.normalize(self.head(x), dim=-1)


class TokenAttentionPool(nn.Module):
    """在冻结的 200 个场景 token 上做轻量注意力池化。

    均值池化会把 200 个点压成一个向量、丢掉空间结构（实测训练集 R@1 也只有
    13%，属于表达力瓶颈而非过拟合）。这里用一个可学习的 CLS query 加一层
    Transformer 把它池化出来，点云塔本身仍保持冻结。
    """

    def __init__(self, dim: int = 1024, heads: int = 8, layers: int = 1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, D)
        x = torch.cat([self.query.expand(tokens.shape[0], 1, -1), tokens], dim=1)
        x = self.encoder(x)
        return F.normalize(self.proj(x[:, 0]), dim=-1)


class OpenShapePointTower(nn.Module):
    """B_full 的点云塔：OpenShape PointBERT 骨干 + 可训练 proj 头。

    为什么需要这个 proj 头：OpenShape 的 `make()` 返回的是
    ``Projected(PointPatchTransformer(...), nn.Linear(dim, out_channel))``，
    但发布的 checkpoint 只含 ``pc_encoder.*``（即点云骨干本身），**没有 proj**。
    所以 B_full 必须自己补上这一层并训练它——它就是把点特征投到 CLIP 文本空间的
    那个对齐头。

    两个实现细节：

    * ``freeze_backbone=True`` 时骨干始终停在 eval 模式。骨干里有 BatchNorm，
      训练模式下会更新 running stats，而我们希望保留预训练统计。
    * 构造骨干时把 ``patch_dropout`` 置 0。上游 forward 在 training 模式下会做
      ``npoint -= patch_dropout``，而 ``patch_dropout=0.35`` 会给出 127.65 这种
      非整数点数，直接传给 FPS 会报错。该属性不进 state_dict，不影响加载。
    """

    def __init__(
        self,
        backbone: nn.Module,
        backbone_dim: int = 512,
        out_dim: int = 512,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(backbone_dim, out_dim)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, xyz: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """xyz (B,N,3) 与 rgb (B,N,3) → (B,out_dim) 归一化特征。"""
        features = torch.cat([xyz, rgb], dim=-1)
        cls = self.backbone(
            xyz.transpose(-1, -2).contiguous(),
            features.transpose(-1, -2).contiguous(),
        )
        return F.normalize(self.proj(cls), dim=-1)


def encode_token_chunks(tower: nn.Module, tokens: torch.Tensor, chunk: int = 64):
    """分块编码，避免一次性把所有场景 token 放进显存/内存。"""
    outputs = []
    for start in range(0, tokens.shape[0], chunk):
        outputs.append(tower(tokens[start : start + chunk]))
    return torch.cat(outputs, dim=0)


def info_nce(sim: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """对称 InfoNCE：sim 为 (B, B) 的 caption-scene 相似度矩阵。"""
    logits = sim / temperature.clamp(min=1e-3)
    labels = torch.arange(sim.shape[0], device=sim.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
    )


@dataclass
class RetrievalReport:
    recall_at: dict[int, float]
    median_rank: float
    mean_rank: float
    queries: int

    def as_row(self, prefix: str = "") -> dict:
        row = {"queries": self.queries}
        for k, value in self.recall_at.items():
            row[f"{prefix}R@{k}"] = round(value, 4)
        row[f"{prefix}median_rank"] = round(self.median_rank, 2)
        row[f"{prefix}mean_rank"] = round(self.mean_rank, 2)
        return row


def retrieval_report(
    similarity: np.ndarray, targets: np.ndarray, ks: tuple[int, ...] = (1, 5, 10)
) -> RetrievalReport:
    """给定 (Q, G) 相似度矩阵与每条 query 的正确场景下标，算 R@K 与排名。"""
    order = np.argsort(-similarity, axis=1, kind="mergesort")
    ranks = np.empty(len(targets), dtype=np.int64)
    for row, target in enumerate(targets):
        ranks[row] = int(np.where(order[row] == target)[0][0]) + 1
    return RetrievalReport(
        recall_at={k: float((ranks <= k).mean()) for k in ks},
        median_rank=float(np.median(ranks)),
        mean_rank=float(ranks.mean()),
        queries=int(len(targets)),
    )
