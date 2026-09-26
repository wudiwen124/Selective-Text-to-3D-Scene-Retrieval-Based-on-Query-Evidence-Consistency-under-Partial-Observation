"""抽取 SceneDepict 全部描述的 CLIP 文本特征，行序与 grid 特征严格对齐。

必须在 dl 环境运行（torch + transformers）：
    D:\\25328\\conda-envs\\dl\\python.exe scripts/extract_caption_features.py

对齐规则（2026-09-22 已用 RoMa 官方 dataloader 钉死）：
grid 特征第 i 行 <-> 第 (i // 10) 个「按 scene_id 升序排列」的场景，
每个场景的 10 条描述连续成块，块内保持 json 文件顺序。

产出 data/interim/caption_features.npz：
    train_captions (5640,) / train_features (5640,512)
    val_captions   (1410,) / val_features   (1410,512)
    train_scene_ids (564,) / val_scene_ids (141,)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "data" / "weights" / "clip-vit-base-patch32"
DESCRIPTIONS = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_train_final_sorted.json",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_val_final_sorted.json",
}
GRID = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_train.npy",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_val.npy",
}
OUT = ROOT / "data" / "interim" / "caption_features.npz"
PER_SCENE = 10

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


def ordered_captions(records: list[dict]) -> tuple[list[str], list[str]]:
    """按 scene_id 升序分块，块内保持文件顺序。"""
    by_scene: dict[str, list[str]] = {}
    for item in records:
        by_scene.setdefault(item["scene_id"], []).append(item["description"])
    scenes = sorted(by_scene)
    captions: list[str] = []
    for scene in scenes:
        texts = by_scene[scene]
        if len(texts) != PER_SCENE:
            raise ValueError(f"{scene} 有 {len(texts)} 条描述，预期 {PER_SCENE}")
        captions.extend(texts)
    return scenes, captions


def main() -> int:
    from transformers import CLIPModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(str(CLIP_DIR))
    # 必须用 text_projection(pooler_output)；CLIPTextModel 不含 text_projection，
    # 用它抽出来的是未投影特征，和 CLIP 联合空间里的 3D 塔对不上（踩过一次）。
    model = CLIPModel.from_pretrained(str(CLIP_DIR))
    model.eval()

    def embed(texts: list[str], batch: int = 64) -> np.ndarray:
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                tokens = tokenizer(
                    texts[start : start + batch],
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                out = model.text_projection(model.text_model(**tokens).pooler_output)
                vectors.append((out / out.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(vectors, axis=0)

    payload: dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        records = json.loads(DESCRIPTIONS[split].read_text(encoding="utf-8"))
        scenes, captions = ordered_captions(records)
        grid = np.load(GRID[split], mmap_mode="r")
        if grid.shape[0] != len(scenes):
            raise AssertionError(
                f"{split}: grid 行数 {grid.shape[0]} != 场景数 {len(scenes)}"
            )
        print(f"{split}: {len(scenes)} 场景 / {len(captions)} 条描述，grid {grid.shape}")
        features = embed(captions)
        payload[f"{split}_captions"] = np.array(captions)
        payload[f"{split}_features"] = features.astype(np.float32)
        payload[f"{split}_scene_ids"] = np.array(scenes)
        print(f"  特征 {features.shape}，对齐校验：第 0 行 -> {scenes[0]}")
        del grid

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **payload)
    print(f"已写入 {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
