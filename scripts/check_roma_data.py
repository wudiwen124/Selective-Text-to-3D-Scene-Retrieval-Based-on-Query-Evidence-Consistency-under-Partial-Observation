"""跑 RoMa 复现之前，先检查数据是否满足官方代码的隐含假设。

官方 `PrecompRegionDataset` / `collate_fn` 有几条**没写进 README 的硬约束**，
违反任何一条都会在训练中途才报错。本脚本把它们全部提前测出来：

1. grid 特征行数 == 场景数；pos 行数一致；描述条数 == 10 × 场景数，
   且每条描述块只属于一个 scene_id（我们的行序假设）。
2. 每个 token 是否严格 L2 归一化（官方特征的经验指纹，用来确认文件没被改坏）。
3. nltk 分词后的最大长度必须 <= 500：`collate_fn` 里写死 `torch.zeros(..., 500)`，
   超长会直接崩。
4. 词表覆盖率：`my_data_vocab.json` 是官方随代码发布的，需要确认它覆盖我们
   这份文本（否则大量 <unk> 会让数字不可比）。

用法：python scripts/check_roma_data.py [--root outputs/roma_repro/bundle]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT / "data" / "scenedepict"
CAPTIONS_PER_SCENE = 10
MAX_LEN = 500


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/roma_repro/bundle",
                    help="prepare_roma_data.py 产出的目录；也可指向 data/scenedepict")
    ap.add_argument("--data-dir", default=None, help="直接指定含 npy/json 的目录")
    ap.add_argument("--vocab", default=None, help="词表 json；默认找 <root>/vocab 再回退")
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else Path(args.root).resolve() / "data"
    if not data_dir.exists():
        data_dir = SD  # 回退到项目标准位置
    candidates = [
        Path(args.vocab) if args.vocab else None,
        Path(args.root).resolve() / "vocab" / "my_data_vocab.json",
        ROOT / "third_party" / "RoMa_port" / "my_data_vocab.json",
    ]
    vocab_path = next((p for p in candidates if p and p.exists()), None)
    if vocab_path is None:
        raise SystemExit("找不到 my_data_vocab.json，请用 --vocab 指定")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

    try:
        from nltk.tokenize import word_tokenize
    except LookupError as exc:  # punkt 数据缺失
        raise SystemExit(f"nltk 分词数据缺失：{exc}\n请先下载 punkt / punkt_tab") from exc

    problems: list[str] = []
    print(f"检查目录：{data_dir}")
    print(f"词表：{vocab_path}（{len(vocab['word2idx'])} 词）")

    for split in ("train", "val"):
        print(f"\n=== {split} ===")
        grid = np.load(data_dir / f"3D_Text_Retrv_grid_{split}.npy", mmap_mode="r")
        pos = np.load(data_dir / f"3D_Text_Retrv_pos_{split}.npy", mmap_mode="r")
        caps = load_json(data_dir / f"3D_Text_Retrv_{split}_final_sorted.json")

        n_scenes = len(caps) // CAPTIONS_PER_SCENE
        print(f"grid {grid.shape} {grid.dtype} / pos {pos.shape} / 描述 {len(caps)} 条 "
              f"→ {n_scenes} 场景")
        if grid.shape[0] != n_scenes:
            problems.append(f"{split}: grid 行数 {grid.shape[0]} != 场景数 {n_scenes}")
        if pos.shape[0] != n_scenes:
            problems.append(f"{split}: pos 行数 {pos.shape[0]} != 场景数 {n_scenes}")
        if len(caps) % CAPTIONS_PER_SCENE:
            problems.append(f"{split}: 描述条数不是 {CAPTIONS_PER_SCENE} 的整数倍")
        for i in range(n_scenes):
            block = caps[i * CAPTIONS_PER_SCENE:(i + 1) * CAPTIONS_PER_SCENE]
            ids = {d["scene_id"] for d in block}
            if len(ids) != 1:
                problems.append(f"{split}: 第 {i} 个描述块含多个 scene_id {ids}")
                break

        # token 归一化指纹（只抽前 20 行）
        sample = np.asarray(grid[: min(20, grid.shape[0])], dtype=np.float32)
        norms = np.linalg.norm(sample, axis=2)
        print(f"token L2 范数：min {norms.min():.4f} max {norms.max():.4f} "
              f"（官方特征应为 1.0000）")
        if abs(norms.min() - 1) > 1e-3 or abs(norms.max() - 1) > 1e-3:
            problems.append(f"{split}: grid token 不是单位长度，文件可能被改坏")

        lens, unk, total = [], Counter(), Counter()
        for d in caps:
            toks = word_tokenize(d["description"].lower())
            lens.append(len(toks) + 2)  # <start> / <end>
            for t in toks:
                total[t] += 1
                if t not in vocab["word2idx"]:
                    unk[t] += 1
        lens_arr = np.array(lens)
        over = int((lens_arr > MAX_LEN).sum())
        oov = sum(unk.values())
        print(f"nltk 分词长度（含 start/end）：max {lens_arr.max()} p99 "
              f"{int(np.percentile(lens_arr, 99))} mean {lens_arr.mean():.1f}")
        print(f"词表覆盖：{1 - oov / sum(total.values()):.3%}；OOV token 次数 {oov}"
              f"（{len(unk)} 种）")
        if over:
            problems.append(f"{split}: {over} 条描述超过 {MAX_LEN} token，collate_fn 会崩")
        if unk:
            top = ", ".join(f"{w}×{c}" for w, c in unk.most_common(10))
            print(f"  最高频 OOV：{top}")

    print()
    if problems:
        print("发现问题：")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("全部检查通过。")


if __name__ == "__main__":
    main()
