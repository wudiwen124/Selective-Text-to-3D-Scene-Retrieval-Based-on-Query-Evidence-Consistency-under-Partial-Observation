"""数据资产自检脚本：一条命令验证基础数据是否完整、对齐、无 split 泄漏。

用法（在工程根目录）：
    D:\\25328\\conda-envs\\t3sr\\python.exe scripts/check_data.py

检查内容：
1. SceneDepict 文本 split 的规模、scene_id 格式、train/val 是否有重叠；
2. SceneDepict 预提取特征 npy 的形状，以及它与文本的行对齐关系；
3. 与 ScanNet 官方 split 的隔离性（SceneDepict train⊆v2train，val⊆v2val）；
4. B_zero 权重文件是否存在且为完整压缩包；
5. 检查 705 个 SceneDepict 场景的 full-scene mesh、统计 `.sens`，并检查标签映射。
"""

from __future__ import annotations

import json
import os
import re
import sys
import zipfile

import numpy as np

# Windows 控制台默认 GBK，直接 print 中文/数学符号会抛 UnicodeEncodeError。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:  # Python < 3.7
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SD = os.path.join(DATA, "scenedepict")
SPLITS = os.path.join(DATA, "scannet", "splits")
WEIGHTS = os.path.join(DATA, "weights")

SCENE_ID = re.compile(r"^scene\d{4}_\d{2}$")


def _ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def load_text(name: str) -> list[dict]:
    with open(os.path.join(SD, name), encoding="utf-8") as f:
        return json.load(f)


def load_split(name: str) -> set[str]:
    path = os.path.join(SPLITS, name)
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def unique_in_order(items: list[dict]) -> list[str]:
    seen, order = set(), []
    for it in items:
        sid = it["scene_id"]
        if sid not in seen:
            seen.add(sid)
            order.append(sid)
    return order


def main() -> int:
    failures = 0
    print("=" * 72)
    print("T3SR 数据自检")
    print("=" * 72)

    # --- 1. 文本 split -------------------------------------------------
    train = load_text("3D_Text_Retrv_train_final_sorted.json")
    val = load_text("3D_Text_Retrv_val_final_sorted.json")
    tr_scenes, va_scenes = unique_in_order(train), unique_in_order(val)
    ids = [x["scene_id"] for x in train + val]
    bad_format = [i for i in ids if not SCENE_ID.match(i)]
    overlap = set(tr_scenes) & set(va_scenes)

    print("\n[1] SceneDepict 文本")
    print(f"    train: {len(train):5d} 条 / {len(tr_scenes):4d} scenes")
    print(f"    val  : {len(val):5d} 条 / {len(va_scenes):4d} scenes")
    print(f"    scene_id 格式非法: {len(bad_format)}  {_ok(not bad_format)}")
    print(f"    train/val scene 重叠: {len(overlap)}  {_ok(not overlap)}")
    failures += bool(bad_format) + bool(overlap)

    # --- 2. 特征对齐 ---------------------------------------------------
    print("\n[2] SceneDepict 特征")
    for tag, scenes, grid_name, pos_name in (
        ("train", tr_scenes, "3D_Text_Retrv_grid_train.npy", "3D_Text_Retrv_pos_train.npy"),
        ("val", va_scenes, "3D_Text_Retrv_grid_val.npy", "3D_Text_Retrv_pos_val.npy"),
    ):
        text_scenes = unique_in_order(train if tag == "train" else val)
        grid = np.load(os.path.join(SD, grid_name), mmap_mode="r")
        pos = np.load(os.path.join(SD, pos_name), mmap_mode="r")
        row_match = grid.shape[0] == len(text_scenes) == pos.shape[0]
        sorted_ok = text_scenes == sorted(text_scenes)
        print(f"    {tag}: grid{grid.shape} pos{pos.shape}")
        print(f"          行数对齐文本 scene 数 {_ok(row_match)}; 文本按 scene_id 升序 {_ok(sorted_ok)}")
        failures += (not row_match) + (not sorted_ok)

    # --- 3. split 隔离 -------------------------------------------------
    print("\n[3] 与 ScanNet v2 官方 split 的隔离性")
    v2 = {k: load_split(f"scannetv2_{k}.txt") for k in ("train", "val", "test")}
    for k, v in v2.items():
        print(f"    ScanNet v2 {k:5s}: {len(v):5d} scenes")
    checks = {
        "SceneDepict-train 全部属于 v2-train": not (set(tr_scenes) - v2["train"]),
        "SceneDepict-val   全部属于 v2-val  ": not (set(va_scenes) - v2["val"]),
        "train 与 val 场景无交集            ": not overlap,
    }
    for name, good in checks.items():
        print(f"    {name}  {_ok(good)}")
        failures += (not good)

    # --- 4. 权重 -------------------------------------------------------
    print("\n[4] B_zero 权重")
    for rel in (
        "openshape-pointbert-vitb32-rgb/model.pt",
        "clip-vit-base-patch32/pytorch_model.bin",
    ):
        path = os.path.join(WEIGHTS, rel)
        if not os.path.exists(path):
            print(f"    {rel:55s} MISSING")
            failures += 1
            continue
        try:
            with zipfile.ZipFile(path) as z:
                z.testzip()
            integrity = "zip-ok"
        except Exception as exc:  # noqa: BLE001
            integrity = f"BROKEN({type(exc).__name__})"
            failures += 1
        print(f"    {rel:55s} {os.path.getsize(path) / 1e6:8.1f} MB  {integrity}")

    # --- 5. ScanNet 原始数据 ------------------------------------------
    print("\n[5] ScanNet 原始数据")
    raw_dir = os.path.join(DATA, "scannet", "raw")
    scan_dir = os.path.join(raw_dir, "scans")
    n_sens = 0
    if os.path.isdir(raw_dir):
        n_sens = sum(
            filename.endswith(".sens")
            for _, _, filenames in os.walk(raw_dir)
            for filename in filenames
        )
    expected_scenes = set(tr_scenes) | set(va_scenes)
    missing_ply, invalid_ply = [], []
    for scene_id in sorted(expected_scenes):
        ply = os.path.join(scan_dir, scene_id, f"{scene_id}_vh_clean_2.ply")
        if not os.path.exists(ply):
            missing_ply.append(scene_id)
            continue
        if os.path.getsize(ply) <= 0:
            invalid_ply.append(scene_id)
            continue
        with open(ply, "rb") as handle:
            if handle.read(3) != b"ply":
                invalid_ply.append(scene_id)

    label_candidates = (
        os.path.join(raw_dir, "scannetv2-labels.combined.tsv"),
        os.path.join(DATA, "scannet", "scannetv2-labels.combined.tsv"),
    )
    label_map = next((path for path in label_candidates if os.path.exists(path)), label_candidates[0])
    print(f"    scannet/raw 下的 .sens 文件数: {n_sens}")
    ply_ok = not missing_ply and not invalid_ply
    print(
        f"    SceneDepict full mesh: {len(expected_scenes) - len(missing_ply)}/"
        f"{len(expected_scenes)}，坏文件 {len(invalid_ply)}  {_ok(ply_ok)}"
    )
    label_ok = os.path.exists(label_map)
    print(f"    scannetv2-labels.combined.tsv: {'已存在' if label_ok else '缺失'}  {_ok(label_ok)}")
    failures += (not ply_ok) + (not label_ok)

    print("\n" + "=" * 72)
    print(f"结果：{'全部通过' if failures == 0 else f'{failures} 项未通过'}")
    print("=" * 72)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
