"""R3.4：连续（checkpoint）曲线的**构成核查**——平台期是真饱和，还是样本组成变化造成的？

外审的问题：短轨迹的场景在后续 checkpoint 里怎么参与？每个覆盖率分箱的查询/场景组成是否变化？
只看分箱均值变平，不能直接断言"再观测更多也没收益"。

现有曲线的实现（`scripts/tarc_causal_pretest.py` 第 210–224 行）有两处需要核实的性质：
  1. 同一批 1500 条 query 在**每个 checkpoint** 都被评测（不是随 checkpoint 换样本）；
  2. 轨迹较短的场景（检查点数 k 较少）在 j ≥ k 之后**被钳在它自己的最后一个检查点**继续参与，
     即"冻结云"仍在 gallery 里，而 `mean_coverage` 对这些场景不再增长。

本脚本重跑一遍 checkpoint 评测（同一模型、同一文本塔、同一 gallery），额外记录
  * 逐场景的覆盖率序列、每场景贡献的 query 数；
  * 逐 query 的 rank（用于做"同一场景内"的配对比较）。
然后给出三项判定：
  A. 每个覆盖率分箱里，仍在增长 vs 已冻结的场景数，以及来自冻结场景的 query 占比；
  B. **只保留最终覆盖率 ≥ 阈值的场景**（默认 0.8）重算曲线：平台期是否仍在；
  C. **场景内配对**：同一场景在"最接近 40% 覆盖率的检查点"与"最接近 80% 的检查点"上的 R@1 之差
     （消除了场景组成变化，只看"同一批场景、同一批 query，多观测 40 个点有没有用"）。

用法（CPU，与 mdepth 渲染不要同时跑，内存只有 ~4 GB 余量）：
    python scripts/check_curve_composition.py --ckpt-dir data/processed/causal_ckpts_d2 \
        --teacher-root data/processed/teacher_root_local \
        --teacher-ckpt outputs/distill/ckpts/roma_sub444_clean_model_best.pth \
        --text-cache outputs/distill/_text_gallery_v3b.npy \
        --gallery configs/prototype_scenes.txt \
        --out outputs/tables/_trial/curve_composition.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

CAPTIONS = 10


def read_list(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=str(ROOT / "data" / "processed" / "causal_ckpts_d2"))
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--text-cache", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--coverage-threshold", type=float, default=0.8)
    ap.add_argument("--bin-width", type=float, default=0.05)
    ap.add_argument("--pair-only", action="store_true",
                    help="只评测最接近 40%% 与 80%% 的两个检查点（配对检验足够，省 40 分钟）")
    ap.add_argument("--encoder-seed", type=int, default=0,
                    help="OpenShape 的 FPS 采样是随机的；不固定则同一检查点两次评测能差 0.5–1 点")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tables" / "_trial" /
                                         "curve_composition.json"))
    args = ap.parse_args()

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    text = np.load(args.text_cache)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    text = text.reshape(n, CAPTIONS, -1)

    ckpt_dir = Path(args.ckpt_dir)
    per_scene_cov: list[np.ndarray] = []
    per_scene_nckpt: list[int] = []
    clouds: list[np.ndarray] = []
    for scene in gallery:
        z = np.load(ckpt_dir / f"{scene}.npz", allow_pickle=True)
        k = int(z["n_checkpoints"])
        per_scene_nckpt.append(k)
        cov = np.asarray(z["meta_absolute_coverage"], dtype=np.float64)[:k] if k else \
            np.zeros(0)
        per_scene_cov.append(cov)
        clouds.append(z)
    k_max = max(per_scene_nckpt)
    print(f"gallery {n} 场景，检查点数 {min(per_scene_nckpt)}–{k_max}"
          f"（中位 {int(np.median(per_scene_nckpt))}）", flush=True)

    # 逐 checkpoint 评测：每个场景用 min(j, k-1) 时刻的云（与既有实现一致）
    from train_distill_point_encoder import build_student, text_embeddings  # noqa: E402
    import torch                                                          # noqa: E402
    import os                                                             # noqa: E402
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    student = ROOT / "outputs" / "distill" / "ckpts" / "student_bp_v3b.pt"
    ck = torch.load(student, map_location="cpu", weights_only=False)
    model = build_student("openshape", (64, 64, 128, 256), ROOT / "src", device, True)
    model.load_state_dict(ck["model"])
    model.eval()

    def encode(items: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(items), 1024), np.float32)
        with torch.no_grad():
            for s in range(0, len(items), 16):
                chunk = items[s:s + 16]
                mx = max(len(a) for a in chunk)
                pad = np.stack([np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)])
                                for a in chunk])
                out[s:s + len(chunk)] = model(torch.as_tensor(pad, device=device)).cpu().numpy()
        return out

    ranks = np.full((k_max, n * CAPTIONS), 10 ** 6, np.int64)
    mean_cov_all = np.array([np.mean([per_scene_cov[si][min(j, per_scene_nckpt[si] - 1)]
                                      for si in range(n) if per_scene_nckpt[si] > 0])
                             for j in range(k_max)])
    j_target = [int(np.argmin(np.abs(mean_cov_all - 0.4))),
                int(np.argmin(np.abs(mean_cov_all - 0.8)))]
    todo = j_target if args.pair_only else list(range(k_max))
    print(f"评测检查点 {len(todo)} 个" + ("（pair-only）" if args.pair_only else ""), flush=True)
    for j in todo:
        active = [si for si in range(n) if per_scene_nckpt[si] > 0]
        if len(active) < 5:
            continue
        items = []
        for si in active:
            z = clouds[si]
            k = per_scene_nckpt[si]
            c = min(j, k - 1)
            items.append(np.concatenate([z[f"ckpt{c:03d}_xyz"], z[f"ckpt{c:03d}_rgb"]], -1))
        torch.manual_seed(args.encoder_seed)      # 逐检查点重置，保证可复现
        Z = encode(items)
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        cols = np.array([si * CAPTIONS + q for si in active for q in range(CAPTIONS)])
        sims = Z @ text.reshape(n * CAPTIONS, -1)[cols].T
        for li, si in enumerate(active):
            order = np.argsort(-sims[:, li * CAPTIONS:(li + 1) * CAPTIONS], axis=0,
                               kind="stable")
            for q in range(CAPTIONS):
                col = order[:, q]
                r = int(np.where(col == li)[0][0])
                ranks[j, si * CAPTIONS + q] = r
        if j % 20 == 0 or j == k_max - 1 or args.pair_only:
            print(f"  checkpoint {j}/{k_max - 1} 完成", flush=True)

    # ---- A. 每个覆盖率分箱的构成 ----
    mean_cov = np.array([np.mean([per_scene_cov[si][min(j, per_scene_nckpt[si] - 1)]
                                  for si in range(n) if per_scene_nckpt[si] > 0])
                         for j in range(k_max)])
    bins = []
    lo = args.bin_width
    evaluated = set(todo)
    while lo < 1.0:
        sel = np.flatnonzero((mean_cov >= lo) & (mean_cov < lo + args.bin_width))
        if sel.size:
            frozen_scenes = int(np.sum(per_scene_nckpt <= sel[0] + 1))
            q_from_frozen = sum(CAPTIONS for si in range(n)
                                if per_scene_nckpt[si] <= sel[0] + 1)
            have = [j for j in sel if j in evaluated]
            rec = {"coverage_lo": round(lo, 3), "n_checkpoints": int(sel.size),
                   "mean_coverage": round(float(mean_cov[sel].mean()), 4),
                   "scenes_already_frozen": frozen_scenes,
                   "query_share_from_frozen": round(q_from_frozen / (n * CAPTIONS), 3)}
            if have:
                rec["R@1"] = round(100 * float((ranks[have] < 1).mean()), 3)
            bins.append(rec)
        lo += args.bin_width

    # ---- B. 只保留最终覆盖率 ≥ 阈值的场景 ----
    survivors = [si for si in range(n) if per_scene_nckpt[si] > 0
                 and float(per_scene_cov[si][-1]) >= args.coverage_threshold]
    surv_rows = np.concatenate([np.arange(si * CAPTIONS, (si + 1) * CAPTIONS)
                                for si in survivors])
    surv_bins = []
    lo = args.bin_width
    while lo < 1.0:
        sel = np.flatnonzero((mean_cov >= lo) & (mean_cov < lo + args.bin_width))
        if sel.size:
            sub = ranks[sel][:, surv_rows]
            surv_bins.append({"coverage_lo": round(lo, 3),
                              "R@1": round(100 * float((sub < 1).mean()), 3)})
        lo += args.bin_width

    # ---- C. 场景内配对：~40% vs ~80% 覆盖率 ----
    j40 = int(np.argmin(np.abs(mean_cov - 0.4)))
    j80 = int(np.argmin(np.abs(mean_cov - 0.8)))
    diffs = []
    for si in survivors:
        a = ranks[j40, si * CAPTIONS:(si + 1) * CAPTIONS]
        b = ranks[j80, si * CAPTIONS:(si + 1) * CAPTIONS]
        if (a < 10 ** 6).all() and (b < 10 ** 6).all():
            diffs.append(float((b < 1).mean() - (a < 1).mean()))
    diffs = np.array(diffs)
    rng = np.random.default_rng(20261011)
    boot = np.array([diffs[rng.integers(0, diffs.size, diffs.size)].mean()
                     for _ in range(2000)]) if diffs.size else np.zeros(1)
    paired = {"coverage_40": round(float(mean_cov[j40]), 4),
              "coverage_80": round(float(mean_cov[j80]), 4),
              "n_scenes": int(diffs.size),
              "delta_r1_points": round(100 * float(diffs.mean()), 3) if diffs.size else None,
              "ci95": [round(100 * float(np.percentile(boot, 2.5)), 3),
                       round(100 * float(np.percentile(boot, 97.5)), 3)] if diffs.size else None,
              "share_scenes_improving": round(float((diffs > 0).mean()), 3) if diffs.size else None}

    out = {"note": "TRIAL RUN (revision plan R3.4)", "k_max": int(k_max),
           "n_scenes": n, "n_query_per_checkpoint": n * CAPTIONS,
           "query_set_constant": True,
           "clamped_scenes": int(np.sum(np.asarray(per_scene_nckpt) <= 1)),
           "bins_all_scenes": bins, "bins_survivors": surv_bins,
           "survivor_threshold": args.coverage_threshold,
           "n_survivors": len(survivors), "paired_40_vs_80": paired}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {path}")
    print("分箱（全体场景）：")
    for b in bins:
        r1 = f"R@1 {b['R@1']:5.2f}  " if "R@1" in b else "R@1   --   "
        print(f"  {b['coverage_lo']:.2f}–{b['coverage_lo'] + args.bin_width:.2f}: "
              f"{r1}已冻结场景 {b['scenes_already_frozen']:3d}  "
              f"来自冻结场景的 query 占比 {b['query_share_from_frozen']:.2f}")
    print(f"场景内配对（40% vs 80%，n={paired['n_scenes']}）："
          f"ΔR@1 = {paired['delta_r1_points']} 点，CI {paired['ci95']}，"
          f"改善场景占比 {paired['share_scenes_improving']}")


if __name__ == "__main__":
    main()
