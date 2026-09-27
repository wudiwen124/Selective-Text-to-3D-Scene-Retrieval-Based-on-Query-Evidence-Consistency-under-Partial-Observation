"""Train B_full (full-scene dual encoder) and report full-scene retrieval metrics.

Run with the dl environment (torch). Two backends:

  # layer 3: frozen SceneDepict grid features + trained text projection
  #          reproduces the plan's Baseline 1 "RoMa Full-Scene Reference"
  dl\\python.exe scripts\\train_b_full.py --backend frozen_features --tag reference --epochs 80

  # layer 2: train a small point encoder on raw clouds (pipeline validation)
  dl\\python.exe scripts\\train_b_full.py --backend pointnet --tag smoke --limit-scenes 24 --epochs 400
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.dual_encoder import (  # noqa: E402
    MiniPointEncoder,
    OpenShapePointTower,
    TextProjection,
    TokenAttentionPool,
    encode_token_chunks,
    info_nce,
    retrieval_report,
)
from t3sr.b_zero import build_point_backbone, load_point_backbone  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


CAPTION_FEATURES = ROOT / "data" / "interim" / "caption_features.npz"
CLOUD_CACHE = ROOT / "data" / "interim" / "cloud_cache.npz"
GRID = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_train.npy",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_val.npy",
}
SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
POINTS_PER_SCENE = 2048
CAPTIONS_PER_SCENE = 10


def query_conditioned_score(
    text: torch.Tensor, tokens: torch.Tensor, attn_temp: torch.Tensor
) -> torch.Tensor:
    """查询引导注意力池化（soft 版本，含 ColBERT 式 max-sim 为其极限）。

    text   : (B, D)        已 L2 归一化的查询嵌入
    tokens : (S, N, D)     场景的 N 个 token（每 token 已 L2 归一化）
    返回   : (B, S)        每条查询对每个场景的分数

    score(q, s) = τ · log Σ_j exp( <t_q, p_sj> / τ )

    τ→0 时退化为 max_j <t_q, p_sj>（ColBERT 后期交互）；τ 越大越接近均值池化。
    与"固定池化"的本质区别：**每个场景的表示随查询而变**，所以模型能对不同
    query 关注场景的不同部位——这正是 object presence 需要的能力。
    """
    similarity = torch.einsum("bd,snd->bsn", text, tokens)
    return torch.logsumexp(similarity / attn_temp.clamp(min=1e-3), dim=-1) * attn_temp.clamp(min=1e-3)


def load_grid_features(
    split: str,
    limit: int | None,
    pooling: str = "mean",
    indices: list[int] | None = None,
) -> np.ndarray:
    """Pool the (n, 200, 1024) grid features into (n, D).

    mean   : 均值池化（最保守）
    max    : 逐维最大（保留显著响应）
    meanmax: 两者拼接（2048 维，几乎零额外成本但表达力明显更强）
    """
    grid = np.load(GRID[split], mmap_mode="r")
    count = grid.shape[0] if limit is None else min(limit, grid.shape[0])
    if indices is not None:
        count = len(indices)
    width = grid.shape[2]
    out_dim = width * 2 if pooling == "meanmax" else width
    pooled = np.empty((count, out_dim), dtype=np.float32)
    rows = range(count) if indices is None else indices
    for position, row in enumerate(rows):
        block = grid[row].astype(np.float32)
        if pooling == "mean":
            pooled[position] = block.mean(axis=0)
        elif pooling == "max":
            pooled[position] = block.max(axis=0)
        else:
            pooled[position, :width] = block.mean(axis=0)
            pooled[position, width:] = block.max(axis=0)
    return pooled


def load_grid_tokens(split: str, limit: int | None) -> np.ndarray:
    """保留全部 200 个点 token，不做池化。"""
    grid = np.load(GRID[split], mmap_mode="r")
    count = grid.shape[0] if limit is None else min(limit, grid.shape[0])
    return np.asarray(grid[:count], dtype=np.float32)


def load_point_clouds(scene_ids: list[str], rng: np.random.Generator) -> np.ndarray:
    """Sample a fixed number of points per scene from the cleaned mesh."""
    from t3sr.scannet_io import (
        read_axis_alignment,
        read_ply_vertices,
        transform_points,
    )

    clouds = np.zeros((len(scene_ids), POINTS_PER_SCENE, 3), dtype=np.float32)
    for index, scene in enumerate(scene_ids):
        scene_dir = SCAN_ROOT / scene
        vertices = read_ply_vertices(scene_dir / f"{scene}_vh_clean_2.ply")
        vertices = transform_points(
            vertices, read_axis_alignment(scene_dir / f"{scene}.txt")
        )
        replace = vertices.shape[0] < POINTS_PER_SCENE
        chosen = vertices[
            rng.choice(vertices.shape[0], POINTS_PER_SCENE, replace=replace)
        ].astype(np.float32)
        center = chosen.mean(axis=0, keepdims=True)
        scale = float(np.linalg.norm(chosen - center, axis=1).max())
        clouds[index] = (chosen - center) / (scale if scale > 0 else 1.0)
    return clouds


def load_point_clouds_rgb(
    scene_ids: list[str], rng: np.random.Generator, points: int
) -> tuple[np.ndarray, np.ndarray]:
    """采样点云并带上颜色，供 OpenShape 点云塔使用（它要求 xyz+rgb 六通道）。"""
    from t3sr.scannet_io import (
        read_axis_alignment,
        read_ply_vertices_rgb,
        transform_points,
    )

    xyz_out = np.zeros((len(scene_ids), points, 3), dtype=np.float32)
    rgb_out = np.zeros((len(scene_ids), points, 3), dtype=np.float32)
    for index, scene in enumerate(scene_ids):
        scene_dir = SCAN_ROOT / scene
        vertices, colors = read_ply_vertices_rgb(
            scene_dir / f"{scene}_vh_clean_2.ply"
        )
        vertices = transform_points(
            vertices, read_axis_alignment(scene_dir / f"{scene}.txt")
        )
        replace = vertices.shape[0] < points
        pick = rng.choice(vertices.shape[0], points, replace=replace)
        chosen = vertices[pick].astype(np.float32)
        center = chosen.mean(axis=0, keepdims=True)
        scale = float(np.linalg.norm(chosen - center, axis=1).max())
        xyz_out[index] = (chosen - center) / (scale if scale > 0 else 1.0)
        rgb_out[index] = colors[pick].astype(np.float32)
    return xyz_out, rgb_out


def load_cloud_cache(
    split: str, scene_ids: list[str], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """从预采样缓存读取点云，避免上传 4.19 GB 的 mesh。

    缓存形状是 (n_scenes, V, N, 3)；这里按场景随机挑一个变体当增广。
    """
    payload = np.load(CLOUD_CACHE, allow_pickle=True)
    cached_scenes = [str(s) for s in payload[f"{split}_scenes"]]
    index = {scene: i for i, scene in enumerate(cached_scenes)}
    missing = [s for s in scene_ids if s not in index]
    if missing:
        raise KeyError(f"{len(missing)} 个场景不在云缓存里，例如 {missing[:3]}")
    rows = np.array([index[s] for s in scene_ids])
    xyz = payload[f"{split}_xyz"][rows]
    rgb = payload[f"{split}_rgb"][rows]
    variants = xyz.shape[1]
    if variants > 1:
        pick = rng.integers(0, variants, size=len(scene_ids))
        xyz = xyz[np.arange(len(scene_ids)), pick]
        rgb = rgb[np.arange(len(scene_ids)), pick]
    else:
        xyz, rgb = xyz[:, 0], rgb[:, 0]
    return xyz.astype(np.float32), rgb.astype(np.float32)


def build_split(
    payload, split: str, limit: int | None, keep: set[str] | None = None
) -> tuple[list[str], torch.Tensor, torch.Tensor, list[int] | None]:
    scene_ids = [str(s) for s in payload[f"{split}_scene_ids"]]
    captions = payload[f"{split}_features"].astype(np.float32)
    if limit:
        scene_ids = scene_ids[:limit]
        captions = captions[: limit * CAPTIONS_PER_SCENE]
    indices = None
    if keep is not None:
        selected = [i for i, s in enumerate(scene_ids) if s in keep]
        indices = selected
        blocks = captions.reshape(len(scene_ids), CAPTIONS_PER_SCENE, -1)
        captions = np.concatenate([blocks[i] for i in selected], axis=0)
        scene_ids = [scene_ids[i] for i in selected]
    captions = torch.tensor(captions).view(len(scene_ids), CAPTIONS_PER_SCENE, -1)
    targets = torch.arange(len(scene_ids))
    return scene_ids, captions, targets, indices


@torch.no_grad()
def subset_scenes(scene_input, index: torch.Tensor):
    """取场景子集；若输入是 (xyz, rgb) 元组则两部分都取。"""
    if isinstance(scene_input, tuple):
        return tuple(part[index] for part in scene_input)
    return scene_input[index]


def move_to(x, device: torch.device):
    """把张量或 (xyz, rgb) 元组搬到目标设备。"""
    if isinstance(x, tuple):
        return tuple(part.to(device) for part in x)
    return x.to(device)


@torch.no_grad()
def encode_scenes(scene_tower, scene_input, chunk: int = 32) -> torch.Tensor:
    """编码场景；一律分块，避免一次性吃下全部场景导致 OOM。

    2026-09-26 踩坑：只有 (xyz, rgb) 元组走了分块，普通张量路径直接一次性
    编码全部 564 个训练场景，最终评估时 Conv1d 中间张量要 1.18 GB 而崩掉
    （`DefaultCPUAllocator: not enough memory`）。现在两条路径都分块。
    """
    if scene_tower is None:
        return scene_input
    if isinstance(scene_input, tuple):
        total = scene_input[0].shape[0]
        chunks = [
            scene_tower(*(part[start : start + chunk] for part in scene_input))
            for start in range(0, total, chunk)
        ]
        return torch.cat(chunks, dim=0)
    total = scene_input.shape[0]
    if total > chunk:
        return torch.cat(
            [scene_tower(scene_input[start : start + chunk])
             for start in range(0, total, chunk)],
            dim=0,
        )
    if getattr(scene_tower, "takes_tokens", False):
        return encode_token_chunks(scene_tower, scene_input)
    return scene_tower(scene_input)


@torch.no_grad()
def evaluate(text_tower, scene_tensor, scene_tower, captions, targets, attn_temp=None):
    text_tower.eval()
    if scene_tower is not None:
        scene_tower.eval()
    flat = text_tower(captions.reshape(-1, captions.shape[-1]))
    if attn_temp is not None:
        similarity = (
            query_conditioned_score(flat, scene_tensor, attn_temp).cpu().numpy()
        )
    else:
        scenes = encode_scenes(scene_tower, scene_tensor)
        similarity = (flat @ scenes.t()).cpu().numpy()
    expanded = targets.repeat_interleave(CAPTIONS_PER_SCENE).cpu().numpy()
    return retrieval_report(similarity, expanded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--backend",
        choices=[
            "frozen_features", "frozen_tokens", "token_attn", "pointnet", "openshape",
            "cached_features",
        ],
        required=True,
    )
    parser.add_argument(
        "--points-per-scene", type=int, default=POINTS_PER_SCENE,
        help="点云采样点数（CPU 冒烟时可调小）",
    )
    parser.add_argument(
        "--clouds-file", type=Path, default=None,
        help="预采样点云缓存 npz；给出后不再从 mesh 读，省去上传 4.19 GB mesh",
    )
    parser.add_argument(
        "--cached-features", type=Path, default=None,
        help="预先算好的场景特征 npz（含 train_features/val_features 与对应 scene_ids）；"
             "配合 --backend cached_features 使用，可接任意骨干"
             "（例如室内预训练的 PointNeXt，见 scripts/cache_indoor_backbone_features.py）",
    )
    parser.add_argument(
        "--unfreeze-point", action="store_true",
        help="openshape backend：解冻点云骨干（默认冻结，只训 proj 与文本侧）",
    )
    parser.add_argument(
        "--attn-temp", type=float, default=0.07,
        help="查询引导注意力池化的温度；趋 0 即 ColBERT 式 max-sim",
    )
    parser.add_argument(
        "--token-stride", type=int, default=1,
        help="token 下采样步长（CPU 上跑注意力池化时用来控制成本）",
    )
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit-scenes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--scene-dim", type=int, default=1024)
    parser.add_argument("--text-hidden", type=int, default=1024)
    parser.add_argument(
        "--pooling", choices=["mean", "max", "meanmax"], default="mean",
        help="frozen_features backend 的池化方式",
    )
    parser.add_argument(
        "--ridge", action="store_true",
        help="闭式岭回归代替 SGD 训练文本投影（秒级、确定性，作为强基线）",
    )
    parser.add_argument(
        "--scenes-file",
        type=Path,
        help="只使用该名单里的场景（例如 configs/prototype_scenes.txt，几何已下载）",
    )
    parser.add_argument(
        "--device", default="auto",
        help="auto（有 CUDA 就用 GPU）/ cuda / cpu",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        print(
            f"设备：cuda（{torch.cuda.get_device_name(0)}，"
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB）"
        )
    else:
        print("设备：cpu（没检测到 CUDA）")

    payload = np.load(CAPTION_FEATURES, allow_pickle=True)
    keep = None
    if args.scenes_file:
        keep = {
            line.split()[0]
            for line in args.scenes_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        print(f"限定到 {len(keep)} 个场景（来自 {args.scenes_file.name}）")
    train_scenes, train_captions, train_targets, train_idx = build_split(
        payload, "train", args.limit_scenes, keep
    )
    val_scenes, val_captions, val_targets, val_idx = build_split(
        payload, "val", args.limit_scenes, keep
    )
    print(f"train 场景 {len(train_scenes)}，val 场景 {len(val_scenes)}")

    if args.backend == "frozen_features":
        train_scene = torch.tensor(
            load_grid_features("train", args.limit_scenes, args.pooling, train_idx)
        )
        val_scene = torch.tensor(
            load_grid_features("val", args.limit_scenes, args.pooling, val_idx)
        )
        train_scene = torch.nn.functional.normalize(train_scene, dim=-1)
        val_scene = torch.nn.functional.normalize(val_scene, dim=-1)
        scene_dim = train_scene.shape[1]
        scene_tower = None
        print(
            f"[frozen_features] train {tuple(train_scene.shape)} "
            f"val {tuple(val_scene.shape)} dim={scene_dim} pooling={args.pooling}"
        )
    elif args.backend == "cached_features":
        if not args.cached_features:
            print("--backend cached_features 需要同时给 --cached-features <npz>")
            return 1
        feature_payload = np.load(args.cached_features, allow_pickle=True)

        def take_features(split: str, scenes: list[str]) -> torch.Tensor:
            ids = [str(s) for s in feature_payload[f"{split}_scenes"]]
            row_of = {s: i for i, s in enumerate(ids)}
            absent = [s for s in scenes if s not in row_of]
            if absent:
                raise KeyError(f"{len(absent)} 个场景不在特征缓存里：{absent[:3]}")
            matrix = feature_payload[f"{split}_features"][[row_of[s] for s in scenes]]
            return torch.tensor(matrix.astype(np.float32))

        train_scene = torch.nn.functional.normalize(
            take_features("train", train_scenes), dim=-1
        )
        val_scene = torch.nn.functional.normalize(
            take_features("val", val_scenes), dim=-1
        )
        scene_dim = train_scene.shape[1]
        scene_tower = None
        print(
            f"[cached_features] train {tuple(train_scene.shape)} "
            f"val {tuple(val_scene.shape)} dim={scene_dim}"
        )
    elif args.backend == "frozen_tokens":
        train_tokens = load_grid_tokens("train", args.limit_scenes)
        val_tokens = load_grid_tokens("val", args.limit_scenes)
        if train_idx is not None:
            train_tokens = train_tokens[train_idx]
            val_tokens = val_tokens[val_idx]
        train_scene = torch.tensor(train_tokens)
        val_scene = torch.tensor(val_tokens)
        scene_dim = train_scene.shape[-1]
        scene_tower = TokenAttentionPool(dim=scene_dim, heads=8, layers=1)
        scene_tower.takes_tokens = True  # type: ignore[attr-defined]
        print(
            f"[frozen_tokens] train {tuple(train_scene.shape)} "
            f"val {tuple(val_scene.shape)} + attention pooling"
        )
    elif args.backend == "token_attn":
        train_tokens = load_grid_tokens("train", args.limit_scenes)
        val_tokens = load_grid_tokens("val", args.limit_scenes)
        if train_idx is not None:
            train_tokens = train_tokens[train_idx]
            val_tokens = val_tokens[val_idx]
        if args.token_stride > 1:
            train_tokens = train_tokens[:, :: args.token_stride]
            val_tokens = val_tokens[:, :: args.token_stride]
        # 每个 token 单独 L2 归一化，使内积是余弦（ColBERT 惯例）
        for array in (train_tokens, val_tokens):
            norm = np.linalg.norm(array, axis=-1, keepdims=True)
            array /= np.maximum(norm, 1e-8)
        train_scene = torch.tensor(train_tokens)
        val_scene = torch.tensor(val_tokens)
        scene_dim = train_scene.shape[-1]
        scene_tower = None
        print(
            f"[token_attn] train {tuple(train_scene.shape)} "
            f"val {tuple(val_scene.shape)}，查询引导注意力池化 τ={args.attn_temp}"
        )
    else:
        scene_dim = args.scene_dim
        if args.backend == "pointnet":
            print(f"[pointnet] sampling {POINTS_PER_SCENE} points per scene from mesh")
            train_scene = torch.tensor(load_point_clouds(train_scenes, rng))
            val_scene = torch.tensor(load_point_clouds(val_scenes, rng))
            scene_tower = MiniPointEncoder(out_dim=scene_dim)
        else:
            if args.clouds_file:
                global CLOUD_CACHE
                CLOUD_CACHE = args.clouds_file
                print(f"[openshape] 从预采样缓存读取点云：{args.clouds_file}")
                train_xyz, train_rgb = load_cloud_cache("train", train_scenes, rng)
                val_xyz, val_rgb = load_cloud_cache("val", val_scenes, rng)
                points = train_xyz.shape[1]
            else:
                points = args.points_per_scene
                print(
                    f"[openshape] sampling {points} points (xyz+rgb) per scene from mesh"
                )
                train_xyz, train_rgb = load_point_clouds_rgb(train_scenes, rng, points)
                val_xyz, val_rgb = load_point_clouds_rgb(val_scenes, rng, points)
            train_scene = (torch.tensor(train_xyz), torch.tensor(train_rgb))
            val_scene = (torch.tensor(val_xyz), torch.tensor(val_rgb))
            backbone, load_report = load_point_backbone()
            print(
                f"  PointBERT 骨干逐键匹配 {load_report['exact_match']}"
                f"（missing {len(load_report['missing_keys'])} / "
                f"unexpected {len(load_report['unexpected_keys'])}）"
            )
            scene_tower = OpenShapePointTower(
                backbone, out_dim=scene_dim, freeze_backbone=not args.unfreeze_point
            )
            total = sum(p.numel() for p in scene_tower.parameters())
            trainable = sum(p.numel() for p in scene_tower.parameters() if p.requires_grad)
            print(f"  可训练 {trainable / 1e6:.2f}M / 总计 {total / 1e6:.2f}M")

    text_tower = TextProjection(out_dim=scene_dim, hidden=args.text_hidden)
    if args.ridge:
        if isinstance(train_scene, tuple):
            print("--ridge 只适用于 frozen_features backend（闭式解需要固定场景向量）")
            return 1
        # 闭式岭回归：把 caption 特征线性映射到场景特征空间。
        # 秒级、确定性、不需要调超参，用来判断"这批冻结特征本身能支撑多好的检索"，
        # 从而把"表征上限"和"优化没调好"两件事分开。
        scene_matrix = train_scene.numpy()
        caption_matrix = train_captions.reshape(-1, train_captions.shape[-1]).numpy()
        target_matrix = np.repeat(scene_matrix, CAPTIONS_PER_SCENE, axis=0)
        lam = float(args.lr) if args.lr > 0 else 1.0
        gram = caption_matrix.T @ caption_matrix + lam * np.eye(caption_matrix.shape[1])
        weights = np.linalg.solve(gram, caption_matrix.T @ target_matrix)

        def project(features: np.ndarray) -> np.ndarray:
            out = features @ weights
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)

    def ridge_report(scene_tensor, captions, targets, name: str):
        scenes = scene_tensor.cpu().numpy()
        scenes = scenes / np.maximum(np.linalg.norm(scenes, axis=1, keepdims=True), 1e-8)
        texts = project(captions.reshape(-1, captions.shape[-1]).cpu().numpy())
        report = retrieval_report(
            texts @ scenes.T,
            targets.repeat_interleave(CAPTIONS_PER_SCENE).cpu().numpy(),
        )
        print(
            f"  ridge {name}: R@1 {report.recall_at[1]:.4f}"
            f"  R@5 {report.recall_at[5]:.4f}  R@10 {report.recall_at[10]:.4f}"
            f"  median rank {report.median_rank:.0f}",
            flush=True,
        )
        return report

        print(f"[ridge] 闭式解，lambda={lam}，pooling={args.pooling}，dim={scene_dim}")
        train_report = ridge_report(train_scene, train_captions, train_targets, "train")
        val_report = ridge_report(val_scene, val_captions, val_targets, "val")
        row = {
            "tag": args.tag,
            "backend": args.backend,
            "mode": f"ridge_{args.pooling}",
            "epochs": 0,
            "batch_size": 0,
            "lr": lam,
            "train_scenes": len(train_scenes),
            "val_scenes": len(val_scenes),
            "elapsed_seconds": 0.0,
            **train_report.as_row("train_"),
            **val_report.as_row("val_"),
        }
        table = ROOT / "outputs" / "tables" / f"b_full_{args.tag}_metrics.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        print(f"metrics -> {table}")
        return 0

    # ---- 搬到目标设备 ----
    train_scene = move_to(train_scene, device)
    val_scene = move_to(val_scene, device)
    train_captions = train_captions.to(device)
    val_captions = val_captions.to(device)
    train_targets = train_targets.to(device)
    val_targets = val_targets.to(device)
    text_tower = text_tower.to(device)
    if scene_tower is not None:
        scene_tower = scene_tower.to(device)

    log_temperature = torch.nn.Parameter(torch.tensor(0.07, device=device))
    attn_temp = (
        torch.tensor(args.attn_temp, device=device)
        if args.backend == "token_attn"
        else None
    )
    parameters = list(text_tower.parameters())
    if scene_tower is not None:
        parameters += list(scene_tower.parameters())
    parameters.append(log_temperature)
    optimizer = optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)

    n_train = len(train_scenes)
    batch_size = min(args.batch_size, n_train)
    steps_per_epoch = max(1, n_train // batch_size)
    history: list[dict] = []
    started = time.perf_counter()
    log_every = max(1, args.epochs // 8)

    for epoch in range(1, args.epochs + 1):
        text_tower.train()
        if scene_tower is not None:
            scene_tower.train()
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            # Sample distinct scenes, one random caption each -> no false negatives.
            picked = torch.from_numpy(
                rng.choice(n_train, size=batch_size, replace=False)
            ).to(device)
            which = torch.from_numpy(
                rng.integers(0, CAPTIONS_PER_SCENE, size=batch_size)
            ).to(device)
            captions = train_captions[picked, which]
            if attn_temp is not None:
                # 查询引导：直接用 batch 内场景的全部 token，不做固定池化
                similarity = query_conditioned_score(
                    text_tower(captions), train_scene[picked], attn_temp
                )
            else:
                # 只编码本 batch 抽到的场景：候选就是 batch 内的其它场景，
                # 同时避免每个 step 都重算全部 564 个场景的池化
                scenes = encode_scenes(scene_tower, subset_scenes(train_scene, picked))
                similarity = text_tower(captions) @ scenes.t()
            loss = info_nce(similarity, log_temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss)
        if epoch % log_every == 0 or epoch == args.epochs:
            report = evaluate(
                text_tower, val_scene, scene_tower, val_captions, val_targets, attn_temp
            )
            history.append(
                {"epoch": epoch, "loss": round(total_loss / steps_per_epoch, 4),
                 **report.as_row()}
            )
            print(
                f"  epoch {epoch:>4}  loss {total_loss / steps_per_epoch:.4f}"
                f"  val R@1 {report.recall_at[1]:.4f}"
                f"  R@5 {report.recall_at[5]:.4f}"
                f"  median rank {report.median_rank:.0f}",
                flush=True,
            )

    train_report = evaluate(
        text_tower, train_scene, scene_tower, train_captions, train_targets, attn_temp
    )
    val_report = evaluate(
        text_tower, val_scene, scene_tower, val_captions, val_targets, attn_temp
    )
    elapsed = time.perf_counter() - started
    print(
        f"\ntrain R@1 {train_report.recall_at[1]:.4f} (overfit check) | "
        f"val R@1 {val_report.recall_at[1]:.4f} R@5 {val_report.recall_at[5]:.4f} "
        f"R@10 {val_report.recall_at[10]:.4f} | {elapsed:.1f}s"
    )

    row = {
        "tag": args.tag,
        "backend": args.backend,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "lr": args.lr,
        "train_scenes": n_train,
        "val_scenes": len(val_scenes),
        "elapsed_seconds": round(elapsed, 1),
        **train_report.as_row("train_"),
        **val_report.as_row("val_"),
    }
    table = ROOT / "outputs" / "tables" / f"b_full_{args.tag}_metrics.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    log = ROOT / "outputs" / "logs"
    log.mkdir(parents=True, exist_ok=True)
    (log / f"b_full_{args.tag}.json").write_text(
        json.dumps({"row": row, "history": history}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ckpt = ROOT / "data" / "processed"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            # 存成 CPU 副本，便于回本地用（本地没有 GPU）
            "text_tower": {k: v.cpu() for k, v in text_tower.state_dict().items()},
            "scene_tower": (
                {k: v.cpu() for k, v in scene_tower.state_dict().items()}
                if scene_tower
                else None
            ),
            "log_temperature": float(log_temperature),
            # 只存可序列化的普通类型：Path 会让 torch.load 的 weights_only
            # 检查在 PyTorch 2.6+ 直接失败（踩过一次）
            "args": {
                k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
            },
        },
        ckpt / f"b_full_{args.tag}.pt",
    )
    print(f"metrics -> {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
