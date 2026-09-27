"""生成「从训练集里扣除 gallery」以及不同规模子集的场景清单。

背景（见 `docs/gallery_split_alignment.md`）：partial benchmark 的 150 场景 gallery
里有 120 个属于 SceneDepict train 划分，模型训练时见过 → 评测泄漏。修法是
**把 gallery 场景从训练集里剔除**（564 → 444）。用户担心"444 是不是太少"，
本脚本负责生成做数据量学习曲线用的嵌套子集清单：

    444 = train − gallery
    333 ⊂ 444
    222 ⊂ 333

子集按 `hashlib.md5(scene_id)` 排序后截取，**确定性**（换机器/换时间结果一致），
且保证嵌套，便于直接比较"多 111 个场景值多少分"。

用法：
    python scripts/make_train_subset.py                # 生成 444/333/222 三份清单
    python scripts/make_train_subset.py --sizes 444    # 只生成 444
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT / "data" / "scenedepict"
TRAIN_JSON = SD / "3D_Text_Retrv_train_final_sorted.json"
GALLERY = ROOT / "configs" / "prototype_scenes.txt"
CAPTIONS_PER_SCENE = 10


def train_scenes() -> list[str]:
    data = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    scenes, seen = [], set()
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        sid = data[i]["scene_id"]
        assert sid not in seen, f"描述块重复：{sid}"
        seen.add(sid)
        scenes.append(sid)
    return scenes


def gallery_scenes() -> list[str]:
    out = []
    for line in GALLERY.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            out.append(line.split("\t")[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", type=int, default=[444, 333, 222])
    ap.add_argument("--random-size", type=int, default=444,
                    help="额外生成一份「从全部 564 里随机抽 N」的对照清单（不排除 gallery），"
                         "用来区分「数据变少」和「被拿走的正好是最富的 120 个场景」；给 0 关闭")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "configs")
    args = ap.parse_args()

    all_train = train_scenes()
    gallery = set(gallery_scenes())
    base = [s for s in all_train if s not in gallery]
    print(f"train {len(all_train)} 减去 gallery 内 {len(all_train) - len(base)} = {len(base)}")

    # 确定性打散（按 md5 排序），再按最大规模到最小规模逐层截取，保证嵌套
    ordered = sorted(base, key=lambda s: hashlib.md5(s.encode()).hexdigest())
    sizes = sorted({s for s in args.sizes}, reverse=True)
    if sizes and sizes[0] > len(ordered):
        raise SystemExit(f"请求 {sizes[0]} > 可用 {len(ordered)}")

    for n in sizes:
        subset = set(ordered[:n])
        keep = [s for s in all_train if s in subset]      # 保持训练集原有顺序
        path = args.out_dir / f"train_subset_{n}.txt"
        path.write_text(
            f"# 训练场景清单（{n} 个）= SceneDepict train − gallery，确定性排序后截取\n"
            + "\n".join(keep) + "\n",
            encoding="utf-8",
        )
        print(f"  {path.name}: {len(keep)} 场景（其中属于 gallery 的 "
              f"{sum(1 for s in keep if s in gallery)} 个，应为 0）")

    if args.random_size:
        n = args.random_size
        # 从全部 564 里按同样的 md5 顺序抽，作为「同样大小但没扣 gallery」的对照
        ordered_all = sorted(all_train, key=lambda s: hashlib.md5(s.encode()).hexdigest())
        subset = set(ordered_all[:n])
        keep = [s for s in all_train if s in subset]
        path = args.out_dir / f"train_subset_{n}random.txt"
        path.write_text(
            f"# 对照清单（{n} 个）：从全部 564 个 train 场景里确定性抽 {n} 个，不排除 gallery\n"
            + "\n".join(keep) + "\n",
            encoding="utf-8",
        )
        print(f"  {path.name}: {len(keep)} 场景（其中属于 gallery 的 "
              f"{sum(1 for s in keep if s in gallery)} 个）")


if __name__ == "__main__":
    main()
