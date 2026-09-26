"""B_zero：加载官方 OpenShape PointBERT (rgb, ViT-B/32) checkpoint。

计划里的 B_zero = OpenShape PointBERT 点云塔 + CLIP ViT-B/32 文本塔。
点云塔的实现在 `third_party/openshape/ppat.py`（OpenShape 把 PointBERT 放在
`ppat.py` 里，`models/__init__.py` 中 `PointBERT` 就映射到 `ppat.make`）。

checkpoint 的 key 与 `PointPatchTransformer` 属性名逐一对齐，对应
scaling=3（dim 512 / depth 12 / heads 8 / mlp_dim 1024 / sa_dim 128 /
patches 128 / prad 0.35 / nsamp 128）与 in_dim=6（xyz + rgb），
输出 512 维 —— 正好和 CLIP ViT-B/32 的文本维度对齐。

注意：checkpoint 里**没有** `proj` 层，`pc_encoder` 直接就是
`PointPatchTransformer`，顶层另有训练用的温度 `tau`。
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn


THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

from openshape.ppat import PointPatchTransformer  # noqa: E402


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "data" / "weights" / "openshape-pointbert-vitb32-rgb" / "model.pt"
)

# scaling=3 的架构参数（由 checkpoint 的 key 反推并与 ppat.make 的表一致）
SCALING3 = dict(
    dim=512, depth=12, heads=8, mlp_dim=1024, sa_dim=128,
    patches=128, prad=0.35, nsamp=128,
)


class OpenShapeBZero(nn.Module):
    """点云塔 + 训练用温度。文本塔用 CLIP ViT-B/32，不在此模块内。"""

    def __init__(self, in_dim: int = 6, **architecture) -> None:
        super().__init__()
        self.pc_encoder = PointPatchTransformer(in_dim=in_dim, **architecture)
        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, xyz: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """xyz (B,N,3) 与 rgb (B,N,3)（已归一化到 [0,1]）-> (B,512)。

        通道数由 checkpoint 反推：`sa.mlp_convs.0` 的输入是 9 通道 =
        3（分组后的相对坐标）+ 6（点特征）。所以 `features` 必须是 xyz+rgb 的
        6 通道拼接，而 `xyz` 单独再传一份作为位置。这与上游
        `Projected.forward` 的调用方式一致。
        """
        self.eval()
        features = torch.cat([xyz, rgb], dim=-1)
        # PointPatchTransformer 内部会把 [B, C, N] 转成 [B, N, C]
        return self.pc_encoder(
            xyz.transpose(-1, -2).contiguous(),
            features.transpose(-1, -2).contiguous(),
        )


def build_point_backbone(in_dim: int = 6, patch_dropout: int = 0) -> PointPatchTransformer:
    """构造 OpenShape PointBERT 骨干（B_full 与 B_zero 共用）。

    ``patch_dropout`` 默认置 0：上游 forward 在 training 模式下会算
    ``npoint = patches - patch_dropout``，而 0.35 会给出非整数点数让 FPS 报错。
    """
    architecture = dict(SCALING3)
    architecture["patch_dropout"] = patch_dropout
    return PointPatchTransformer(in_dim=in_dim, **architecture)


def load_point_backbone(
    checkpoint: Path | str = DEFAULT_CHECKPOINT, in_dim: int = 6
) -> tuple[PointPatchTransformer, dict]:
    """只构造并加载点云骨干（不带 tau），供 B_full 当初始化用。"""
    backbone = build_point_backbone(in_dim=in_dim)
    state = torch.load(checkpoint, map_location="cpu")
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    # checkpoint 里多了顶层的 tau，属于训练时的温度参数，骨干用不到
    backbone_state = {k[len("pc_encoder.") :]: v for k, v in state.items() if k.startswith("pc_encoder.")}
    missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
    return backbone, {
        "checkpoint": str(checkpoint),
        "tensors": len(backbone_state),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "exact_match": not missing and not unexpected,
    }


def load_b_zero(
    checkpoint: Path | str = DEFAULT_CHECKPOINT, in_dim: int = 6
) -> tuple[OpenShapeBZero, dict]:
    """构造模型并严格加载 checkpoint，返回 (model, 加载报告)。"""
    model = OpenShapeBZero(in_dim=in_dim, **SCALING3)
    state = torch.load(checkpoint, map_location="cpu")
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    missing, unexpected = model.load_state_dict(state, strict=False)
    report = {
        "checkpoint": str(checkpoint),
        "tensors": len(state),
        "parameters_millions": round(
            sum(p.numel() for p in model.parameters()) / 1e6, 2
        ),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "exact_match": not missing and not unexpected,
    }
    model.eval()
    return model, report


def encode_point_clouds(
    model: OpenShapeBZero,
    xyz: np.ndarray,
    rgb: np.ndarray,
    batch_size: int = 8,
) -> np.ndarray:
    """把 (B,N,3) 的点与颜色编码成 (B,512) 的 L2 归一化特征。

    上游预处理：单位球归一化 + 颜色归一到 [0,1]。
    """
    features = []
    with torch.no_grad():
        for start in range(0, len(xyz), batch_size):
            batch_xyz = torch.tensor(xyz[start : start + batch_size], dtype=torch.float32)
            batch_rgb = torch.tensor(rgb[start : start + batch_size], dtype=torch.float32)
            out = model(batch_xyz, batch_rgb)
            features.append(torch.nn.functional.normalize(out, dim=-1).numpy())
    return np.concatenate(features, axis=0)
