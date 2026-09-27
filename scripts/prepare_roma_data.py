"""把项目标准数据整理成 RoMa 官方代码要求的目录布局。

为什么需要这个脚本
------------------
官方 `third_party/RoMa/BiGRU/lib/datasets/image_caption.py` 里，our_data 分支把
路径**写死**成相对路径 `../data/3D_Text_Retrv_grid_train.npy` 等，也就是要求

    <run_root>/data/3D_Text_Retrv_*.npy|json     # 点云 token 特征 + 位置 + 文本
    <run_root>/vocab/my_data_vocab.json          # 官方词表
    <run_root>/BiGRU/train.py                    # 在 <run_root>/BiGRU 下运行

本脚本只做「把已有文件摆到正确位置」这一件事，不改动任何数据内容（除可选的
float32 转换，见下）。本地和云端用同一份脚本，保证两边布局一致。

关于 --float32
--------------
官方发布的是 float64（(N, 200, 1024) 约 1.1 GB）。训练代码里
`pointclouds = torch.Tensor(image)` 会把它们**转成 float32**，所以落成 float32
与官方流程在数学上等价（同样的数值，只是提前做了转换），但文件体积减半，
上传/加载都更快。默认开启；用 --no-float32 保留原样。

用法
----
    python scripts/prepare_roma_data.py --out outputs/roma_repro/run
    python scripts/prepare_roma_data.py --out /root/roma_run --limit-scenes 16
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT / "data" / "scenedepict"
VOCAB_SRC = ROOT / "third_party" / "RoMa_port" / "my_data_vocab.json"

SPLITS = ("train", "val")
ARRAY_KEYS = ("grid", "pos")
CAPTIONS_PER_SCENE = 10


def _npy_name(key: str, split: str) -> str:
    return {
        "grid": f"3D_Text_Retrv_grid_{split}.npy",
        "pos": f"3D_Text_Retrv_pos_{split}.npy",
    }[key]


def _json_name(split: str) -> str:
    return f"3D_Text_Retrv_{split}_final_sorted.json"


def load_block_scene_ids(split: str) -> list[str]:
    """确认 json 是「每场景 10 条、按场景连续」的块状结构，并返回按块排列的 scene_id。"""
    data = json.loads((SD / _json_name(split)).read_text(encoding="utf-8"))
    if len(data) % CAPTIONS_PER_SCENE:
        raise SystemExit(f"{split}: 描述条数 {len(data)} 不是 {CAPTIONS_PER_SCENE} 的整数倍")
    n_scenes = len(data) // CAPTIONS_PER_SCENE
    scenes: list[str] = []
    for i in range(n_scenes):
        block_data = data[i * CAPTIONS_PER_SCENE:(i + 1) * CAPTIONS_PER_SCENE]
        block = {d["scene_id"] for d in block_data}
        if len(block) != 1:
            raise SystemExit(f"{split}: 第 {i} 个描述块里出现了多个 scene_id：{block}")
        scenes.append(block_data[0]["scene_id"])
    return scenes


def check_caption_blocks(split: str) -> int:
    return len(load_block_scene_ids(split))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run root，脚本会在其下建 data/ 与 vocab/")
    ap.add_argument("--limit-scenes", type=int, default=None, help="只取前 N 个场景（冒烟用）")
    ap.add_argument("--train-scenes-file", default=None,
                    help="只保留清单里的训练场景（用于「从训练集扣除 gallery」做干净评测）")
    ap.add_argument("--no-float32", action="store_true", help="保留官方 float64，不做转换")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "vocab").mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        n_scenes_json = check_caption_blocks(split)
        n_take = n_scenes_json if args.limit_scenes is None else min(args.limit_scenes, n_scenes_json)

        # 可选：按清单选训练场景（val 一律保持完整）
        rows = list(range(n_take))
        if split == "train" and args.train_scenes_file:
            wanted = [l.strip() for l in Path(args.train_scenes_file).read_text(encoding="utf-8").splitlines()
                      if l.strip() and not l.startswith("#")]
            order = load_block_scene_ids(split)
            missing = [s for s in wanted if s not in order]
            if missing:
                raise SystemExit(f"清单里有 {len(missing)} 个场景不在 train 划分，例如 {missing[:3]}")
            rows = [order.index(s) for s in wanted]
            n_take = len(rows)
            print(f"train 按清单筛选：{n_take} 个场景")

        for key in ARRAY_KEYS:
            src = SD / _npy_name(key, split)
            arr = np.load(src, mmap_mode="r")
            if arr.shape[0] != n_scenes_json:
                raise SystemExit(f"{src.name} 行数 {arr.shape[0]} != json 场景数 {n_scenes_json}")
            dst = out / "data" / _npy_name(key, split)
            chunk = np.asarray(arr[rows])
            if not args.no_float32:
                chunk = chunk.astype(np.float32)
            np.save(dst, chunk)
            print(f"{split:5s} {key:4s} -> {dst}   shape={chunk.shape} dtype={chunk.dtype} "
                  f"({dst.stat().st_size / 1e6:.1f} MB)")
            del arr, chunk

        data = json.loads((SD / _json_name(split)).read_text(encoding="utf-8"))
        sub = [d for r in rows for d in data[r * CAPTIONS_PER_SCENE:(r + 1) * CAPTIONS_PER_SCENE]]
        dst = out / "data" / _json_name(split)
        dst.write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{split:5s} text  -> {dst}   {len(sub)} 条描述 / {n_take} 场景")

    shutil.copyfile(VOCAB_SRC, out / "vocab" / "my_data_vocab.json")
    print(f"vocab -> {out / 'vocab' / 'my_data_vocab.json'}")
    print(f"\n完成。运行方式：cd {out / 'BiGRU'} && python train.py --data_name our_data ...")


if __name__ == "__main__":
    main()
