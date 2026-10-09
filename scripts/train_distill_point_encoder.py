"""把「冻结的 grid 特征 + DAP」蒸馏进一个**能编码任意点云**的学生编码器（路径 2 的 path B）。

为什么需要
----------
grid 特征是作者针对**完整场景**预提取的、提取器未发布（见
`docs/grid_feature_provenance.md`），所以部分观测下算不出特征 → 主线的 partial 实验
必须换成"自己能跑任意点云"的编码器。本脚本训练这个编码器。

严格性（对应研究计划的蒸馏变体 a）
----------------------------------
* 教师：`sub444_clean` 的 RoMa（**只在 444 个非 gallery 场景上训过**），冻结；
* 输入：**完整场景**点云（cloud_cache 的 4 个采样变体）；
* 目标：该场景 grid 特征经教师点云塔得到的场景嵌入（1024 维，已 L2 归一化）；
* **不使用**部分点云去拟合完整场景特征（那是计划明令禁止的变体 b），
  也不使用 oracle coverage 或未来帧。

评测
----
* 场景嵌入与教师的一致度（cosine）；
* 150-scene gallery 上的 Text→Point cloud 检索（用教师冻结的**文本塔**，只换场景侧）；
* 可选：对点云做空间裁剪模拟部分观测，看检索如何退化（第一手信号，真实 partial 协议
  仍需 `.sens` 重放，见 docs）。

用法（实例上，run_root 里要有 data/ 与 BiGRU/）：
    python train_distill_point_encoder.py \
      --clouds /root/autodl-tmp/t3sr/interim/cloud_cache.npz \
      --teacher-root /root/roma_sub/sub444_clean \
      --teacher-data /root/roma_run/data \
      --train-scenes /root/t3sr/configs/train_subset_444.txt \
      --gallery /root/t3sr/configs/prototype_scenes.txt \
      --loss distill --epochs 120 --out /root/distill/student_distill.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CAPTIONS_PER_SCENE = 10


# --------------------------------------------------------------------------- 学生模型
def knn_idx(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """(B,N,3) -> (B,N,k) 邻居索引（**展平后的全局索引**；在 xyz 上建一次图，各层复用）。"""
    from torch_cluster import knn
    B, N, _ = xyz.shape
    flat = xyz.reshape(B * N, 3)
    batch = torch.arange(B, device=xyz.device).repeat_interleave(N)
    _, col = knn(flat, flat, k, batch, batch)
    return col.view(B, N, k)


class EdgeConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * in_ch, out_ch), nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        k = idx.size(-1)
        # 用 index_select 取邻居：idx 是展平后的全局索引。之前用 torch.gather + (B,N,N,C)
        # 的广播视图，CUDA kernel 会把它实体化 → 直接 OOM（单次要 32 GiB）
        neigh = x.reshape(B * N, C).index_select(0, idx.reshape(-1)).view(B, N, k, C)
        base = x.unsqueeze(2).expand(B, N, k, C)
        edge = torch.cat([base, neigh - base], dim=-1).reshape(B * N * k, 2 * C)
        out = self.net(edge).reshape(B, N, k, -1)
        return out.max(dim=2).values


class DGCNNEncoder(nn.Module):
    """轻量 DGCNN：4 层 EdgeConv + 全局 max pool + MLP 头，输出 1024 维单位向量。"""

    def __init__(self, in_dim: int = 6, k: int = 16, dims=(64, 64, 128, 256), out_dim: int = 1024):
        super().__init__()
        self.k = k
        self.layers = nn.ModuleList()
        prev = in_dim
        for d in dims:
            self.layers.append(EdgeConv(prev, d))
            prev = d
        self.head = nn.Sequential(
            nn.Linear(sum(dims), 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(512, out_dim),
        )

    def forward(self, x: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
        if idx is None:
            idx = knn_idx(x[..., :3], self.k)
        feats = []
        h = x
        for layer in self.layers:
            h = layer(h, idx)
            feats.append(h)
        pooled = torch.cat(feats, dim=-1).max(dim=1).values
        return F.normalize(self.head(pooled), dim=-1)


class PointBERTStudent(nn.Module):
    """用 OpenShape PointBERT 骨干（可冻结）+ 投影头当学生。

    骨干输入约定见 `src/t3sr/b_zero.py`：xyz 通道在前，(B,3,N)，特征 (B,6,N)；
    这里统一收 (B,N,6) 的拼接点云，内部转置。
    """

    def __init__(self, backbone: nn.Module, out_dim: int = 1024, freeze: bool = True):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, out_dim))
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xyz = x[..., :3].transpose(-1, -2).contiguous()
        feats = x.transpose(-1, -2).contiguous()
        f = self.backbone(xyz, feats)
        return F.normalize(self.head(f), dim=-1)


def build_student(kind: str, dims, repo_src: Path | None, device, freeze_backbone: bool):
    if kind == "dgcnn":
        return DGCNNEncoder(in_dim=6, dims=dims).to(device)
    if repo_src is None:
        raise SystemExit("--backbone openshape 需要 --repo-src 指向本项目 src/ 目录")
    sys.path.insert(0, str(repo_src))
    from t3sr.b_zero import load_point_backbone  # noqa: E402

    backbone, info = load_point_backbone(in_dim=6)
    print(f"  OpenShape 骨干：{info}", flush=True)
    return PointBERTStudent(backbone, freeze=freeze_backbone).to(device)


# --------------------------------------------------------------------------- 数据/教师
def block_scenes(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        sid = data[i]["scene_id"]
        if not out or out[-1] != sid:
            out.append(sid)
    return out


def read_list(path: Path) -> list[str]:
    """清单文件：每行取第一个字段（兼容 `scene_id<TAB>split<...>` 的 gallery 文件）。"""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def load_cloud_cache(path: Path):
    z = np.load(path, allow_pickle=True)
    out = {}
    for split in ("train", "val"):
        xyz = z[f"{split}_xyz"]                      # (S, V, N, 3)
        rgb = z.get(f"{split}_rgb")
        rgb = rgb if rgb is not None else np.zeros_like(xyz)
        scenes = [str(s) for s in z[f"{split}_scenes"]]
        out[split] = {"xyz": xyz, "rgb": rgb, "scenes": scenes}
    return out


@torch.no_grad()
def teacher_embeddings(teacher_root: Path, teacher_data: Path, ckpt: Path, device) -> dict[str, np.ndarray]:
    """用冻结教师把每个场景的 grid 特征编码成 1024 维场景嵌入。"""
    sys.path.insert(0, str(teacher_root / "BiGRU"))
    from lib.vse import VSEModel  # noqa: E402

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    opt = ck["opt"]
    model = VSEModel(opt)
    model.load_state_dict(ck["model"])
    model.val_start()
    model.img_enc.to(device).eval()

    out: dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        grid = np.load(teacher_data / f"3D_Text_Retrv_grid_{split}.npy", mmap_mode="r")
        pos = np.load(teacher_data / f"3D_Text_Retrv_pos_{split}.npy", mmap_mode="r")
        scenes = block_scenes(teacher_data / f"3D_Text_Retrv_{split}_final_sorted.json")
        pos = np.array(pos, dtype=np.float32)   # 复制一份：memmap 视图是只读的，下面要就地归一化
        for d in range(2):  # 与官方 dataloader 一致的逐场景 min-max 归一化
            lo = pos[:, :, d].min(axis=1, keepdims=True)
            hi = pos[:, :, d].max(axis=1, keepdims=True)
            pos[:, :, d] = (pos[:, :, d] - lo) / np.maximum(hi - lo, 1e-12)
        with torch.no_grad():
            for s in range(0, len(scenes), 32):
                e = min(s + 32, len(scenes))
                g = torch.as_tensor(np.asarray(grid[s:e], np.float32), device=device)
                p = torch.as_tensor(pos[s:e], device=device)
                lens = torch.full((e - s,), g.shape[1], dtype=torch.float32, device=device)
                _, emb2 = model.img_enc(g, lens, p)
                for i, sid in enumerate(scenes[s:e]):
                    out[sid] = emb2[i].cpu().numpy()
        del grid, pos
    return out


@torch.no_grad()
def text_embeddings(teacher_root: Path, ckpt: Path, captions: list[str], device,
                    txt_state: dict | None = None) -> np.ndarray:
    """用教师文本塔编码描述。给了 ``txt_state`` 就用它覆盖文本塔权重
    （联合微调后的模型要用自己那份文本塔）。"""
    sys.path.insert(0, str(teacher_root / "BiGRU"))
    from lib.vocab import deserialize_vocab
    from lib.datasets.image_caption import process_caption
    from lib.vse import VSEModel

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    opt = ck["opt"]
    vocab = deserialize_vocab(str(teacher_root / "vocab" / "my_data_vocab.json"))
    vocab.add_word("<mask>")
    opt.vocab_size = len(vocab)
    model = VSEModel(opt)
    model.load_state_dict(ck["model"])
    if txt_state is not None:
        model.txt_enc.load_state_dict(txt_state)
    model.val_start()
    model.txt_enc.to(device).eval()
    embs = np.zeros((len(captions), opt.embed_size), np.float32)
    for s in range(0, len(captions), 25):
        e = min(s + 25, len(captions))
        toks = [process_caption(vocab, c) for c in captions[s:e]]
        lengths = torch.tensor([len(t) for t in toks], dtype=torch.float32, device=device)
        padded = torch.zeros(e - s, 500, dtype=torch.long)
        for i, t in enumerate(toks):
            padded[i, :len(t)] = t
        _, emb2 = model.txt_enc(padded.to(device), lengths, None)
        embs[s:e] = emb2.cpu().numpy()
    return embs


# --------------------------------------------------------------------------- 训练
def build_batch(entry, scenes: list[str], scene_row: dict[str, tuple[str, int]], variant: int):
    xs, idx = [], []
    for sid in scenes:
        split, row = scene_row[sid]
        xs.append(np.concatenate([entry[split]["xyz"][row, variant],
                                  entry[split]["rgb"][row, variant]], axis=-1))
        idx.append(sid)
    return np.stack(xs).astype(np.float32), idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", default=None, help="默认 <teacher-root>/runs/<tag>/checkpoint_44.pth")
    ap.add_argument("--train-scenes", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--loss", default="distill", choices=["distill", "infonce", "both"])
    ap.add_argument("--dims", default="64,64,128,256", help="EdgeConv 各层宽度")
    ap.add_argument("--backbone", default="dgcnn", choices=["dgcnn", "openshape"])
    ap.add_argument("--freeze-backbone", action="store_true", help="只训投影头（预训练骨干时推荐）")
    ap.add_argument("--freeze-epochs", type=int, default=0,
                    help="前 K 个 epoch 冻结骨干只训头，之后再解冻（预训练骨干的稳定配方）")
    ap.add_argument("--repo-src", default=None, help="本项目 src/ 目录（openshape 骨干需要）")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-scenes", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entry = load_cloud_cache(Path(args.clouds))
    scene_row = {}
    for split in ("train", "val"):
        for i, sid in enumerate(entry[split]["scenes"]):
            scene_row[sid] = (split, i)

    teacher_root = Path(args.teacher_root)
    ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else \
        next((teacher_root / "runs").glob("*/checkpoint_44.pth"))
    print(f"教师 checkpoint: {ckpt}", flush=True)

    print("计算教师场景嵌入 ...", flush=True)
    t0 = time.time()
    emb_cache = out_path.with_name("teacher_scene_embeddings.npz")
    if emb_cache.exists():
        z = np.load(emb_cache, allow_pickle=True)
        teacher = {str(k): z[k] for k in z.files}
        print(f"  复用缓存 {emb_cache}", flush=True)
    else:
        teacher = teacher_embeddings(teacher_root, Path(args.teacher_data), ckpt, device)
        np.savez(emb_cache, **teacher)
    print(f"  教师嵌入 {len(teacher)} 个场景，用时 {time.time() - t0:.0f}s", flush=True)

    train_scenes = read_list(Path(args.train_scenes))
    gallery = read_list(Path(args.gallery))
    gallery_val = [s for s in gallery if scene_row.get(s, ("", 0))[0] == "val"]
    val_scenes = [s for s in entry["val"]["scenes"] if s not in set(gallery)]  # 111 个非 gallery val 场景
    print(f"训练场景 {len(train_scenes)} / 选模型用 val {len(val_scenes)} / 评测 gallery {len(gallery)}"
          f"（其中 val {len(gallery_val)}）", flush=True)

    dims = tuple(int(x) for x in args.dims.split(","))
    model = build_student(args.backbone, dims,
                          Path(args.repo_src) if args.repo_src else None,
                          device, args.freeze_backbone)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"学生参数量 {sum(p.numel() for p in model.parameters())/1e6:.2f}M"
          f"（可训练 {sum(p.numel() for p in trainable)/1e6:.2f}M）", flush=True)
    backbone_params = []
    if args.freeze_epochs > 0 and hasattr(model, "backbone"):
        backbone_params = list(model.backbone.parameters())
        for p in backbone_params:
            p.requires_grad_(False)
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"  前 {args.freeze_epochs} 个 epoch 冻结骨干，只训头（可训练 "
              f"{sum(p.numel() for p in trainable)/1e6:.2f}M）", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # 文本模板（infonce 用）：每个场景一条描述
    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    text_emb = None
    if args.loss in ("infonce", "both"):
        print("计算文本嵌入（infonce 用，每场景 10 条描述全算）...", flush=True)
        caps = [c for s in train_scenes for c in caps_by_scene[s]]
        text_emb = torch.as_tensor(text_embeddings(teacher_root, ckpt, caps, device), device=device)
    # 场景 -> 该场景 10 条描述在 text_emb 里的行号（训练时随机抽一条当正样本）
    scene_pos = {s: list(range(i * CAPTIONS_PER_SCENE, (i + 1) * CAPTIONS_PER_SCENE))
                 for i, s in enumerate(train_scenes)}
    teacher_t = {s: torch.as_tensor(v, device=device) for s, v in teacher.items()}

    best = -1.0
    rng = np.random.default_rng(0)
    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs and backbone_params:
            for p in backbone_params:
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.2, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - epoch)
            print(f"epoch {epoch}: 解冻骨干，学习率降为 {args.lr * 0.2:g}", flush=True)
        model.train()
        order = rng.permutation(len(train_scenes))
        tot, nb = 0.0, 0
        for s in range(0, len(order), args.batch_scenes):
            sel = [train_scenes[i] for i in order[s:s + args.batch_scenes]]
            v = int(rng.integers(0, entry["train"]["xyz"].shape[1]))
            x, ids = build_batch(entry, sel, scene_row, v)
            xb = torch.as_tensor(x, device=device)
            emb = model(xb)
            loss = torch.zeros((), device=device)
            if args.loss in ("distill", "both"):
                tgt = torch.stack([teacher_t[i] for i in ids])
                loss = loss + (1 - F.cosine_similarity(emb, tgt, dim=-1)).mean()
            if args.loss in ("infonce", "both"):
                pos = torch.stack([text_emb[scene_pos[i][int(rng.integers(0, CAPTIONS_PER_SCENE))]]
                                   for i in ids])
                logits = emb @ pos.t() / 0.07
                lab = torch.arange(len(ids), device=device)
                loss = loss + 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                x, ids = build_batch(entry, val_scenes, scene_row, 0)
                emb = model(torch.as_tensor(x, device=device))
                tgt = torch.stack([teacher_t[i] for i in ids])
                cos = F.cosine_similarity(emb, tgt, dim=-1).mean().item()
            print(f"epoch {epoch + 1:3d}  loss {tot / max(nb, 1):.4f}  val cos(学生,教师) {cos:.3f}", flush=True)
            if cos > best:
                best = cos
                torch.save({"model": model.state_dict(), "args": vars(args), "val_cos": cos}, out_path)
    print(f"最佳 val cos {best:.3f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
