"""TARC 决定性预检验：真实因果粒度下，轨迹特征是否带来静态置信度之外的增量？

与只有 5 个离线 stage 的 `pretest_tarc_trajectory_signal.py` 不同，这里用
`export_causal_checkpoints.py` 导出的 **Δ=10 可用帧**检查点，并严格按在线语义构造：

* 时钟 = 检查点序号 j（0..K-1）。第 j 个时刻，每个场景用自己的 **第 min(j, K_i-1) 个**
  检查点表示（即"到那时为止最后一次观测"），据此重建 150-scene gallery 的检索状态；
* 评测位置 = 5 个离线 coverage stage，但特征只取"不晚于该 stage 源帧"的历史；
* 静态特征：top-1 相似度 / margin / 归一化熵 / log1p(观测体素) / Δ观测体素 / 相机跨度；
* 轨迹特征（仅当前与过去）：winner survival、flip rate、RRP、top-5 Jaccard、
  JS 散度、margin 与 winner 分数的一阶差分、embedding drift；
* 评测：**按 scene 分组的 5 折 CV** 得 out-of-fold 风险预测，再对 AURC 做
  **paired scene-cluster bootstrap**（B=1000）。

判据：ΔAURC(static+traj − static) 的 95% CI 不跨 0 且为负 → TARC 前提成立；
否则 TARC No-Go（论文走形态 B）。

用法（实例上）：
    python tarc_causal_pretest.py --student /root/distill/student_bp_v3b.pt \
      --repo-src /root/t3sr/src --ckpt-dir /root/causal_ckpts \
      --partial-json-dir /root/partial_json --teacher-root /root/roma_run \
      --teacher-data /root/roma_run/data \
      --teacher-ckpt /root/distill/roma_sub444_clean_model_best.pth \
      --gallery configs/prototype_scenes.txt --out /root/distill/tarc_pretest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def softmax_norm(col: np.ndarray, scale: float = 10.0) -> np.ndarray:
    z = scale * (col - col.max())
    p = np.exp(z)
    return p / p.sum()


def entropy_norm(col: np.ndarray) -> float:
    p = softmax_norm(col)
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(col)))


def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    p, q = softmax_norm(a), softmax_norm(b)
    m = 0.5 * (p + q)
    kl = lambda x, y: float(np.sum(x * np.log((x + 1e-12) / (y + 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = int(labels.sum()), int((1 - labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def aurc(err: np.ndarray, conf: np.ndarray) -> float:
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(err[order]) / (np.arange(len(order)) + 1)
    return float(cum.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--partial-json-dir", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student, text_embeddings
    from sklearn.linear_model import LogisticRegression

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [
                d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    caps = [c for s in gallery for c in caps_by_scene[s]]

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    point = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, True)
    point.load_state_dict(ck["model"])
    point.eval()
    text = text_embeddings(Path(args.teacher_root), Path(args.teacher_ckpt), caps, device)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)

    def encode(items: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(items), 1024), np.float32)
        with torch.no_grad():
            for s in range(0, len(items), 16):
                chunk = items[s:s + 16]
                mx = max(len(a) for a in chunk)
                pad = np.stack([np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)])
                                for a in chunk])
                out[s:s + len(chunk)] = point(torch.as_tensor(pad, device=device)).cpu().numpy()
        return out

    # ---- 读检查点 ----
    meta: dict[str, dict] = {}
    all_items: list[np.ndarray] = []
    owner: list[tuple[int, int]] = []
    for si, scene in enumerate(gallery):
        z = np.load(Path(args.ckpt_dir) / f"{scene}.npz")
        k = int(z["n_checkpoints"])
        meta[scene] = {
            "k": k,
            "frame": z["meta_source_frame_index"].astype(float),
            "n_obs": z["meta_n_observed_voxels"].astype(float),
            "pose": z["meta_pose_span_m"].astype(float),
            "cov": z["meta_absolute_coverage"].astype(float),
        }
        for i in range(k):
            all_items.append(np.concatenate([z[f"ckpt{i:03d}_xyz"], z[f"ckpt{i:03d}_rgb"]], -1))
            owner.append((si, i))
    print(f"检查点共 {len(all_items)} 个（{n} 场景）", flush=True)
    E = encode(all_items)
    K_max = max(m["k"] for m in meta.values())
    emb = np.zeros((n, K_max, 1024), np.float32)
    for (si, i), e in zip(owner, E):
        emb[si, i] = e / max(float(np.linalg.norm(e)), 1e-12)
    del E

    # ---- 逐检查点重建 gallery 检索状态 ----
    all_cols = np.arange(n * CAPTIONS_PER_SCENE)
    n_cols = n * CAPTIONS_PER_SCENE
    winner = np.full((K_max, n_cols), -1, dtype=np.int32)
    top1 = np.zeros((K_max, n_cols), np.float32)
    margin = np.zeros((K_max, n_cols), np.float32)
    ent = np.zeros((K_max, n_cols), np.float32)
    rank = np.full((K_max, n_cols), 10 ** 6, dtype=np.int32)
    jsd = np.zeros((K_max, n_cols), np.float32)
    prev_cols = np.zeros((n_cols, n), np.float32)
    # 保存每个检查点的完整分数矩阵（-1e9 表示该场景此刻不在 gallery 里），
    # 用于按计划定义计算 RRP：**当前 winner** 在历史检查点里的名次（不是目标场景的名次！）
    S = np.full((K_max, n, n_cols), -1e9, dtype=np.float32)
    for j in range(K_max):
        Z = np.zeros((n, 1024), np.float32)
        active = []
        for si, scene in enumerate(gallery):
            k = meta[scene]["k"]
            if k == 0:
                continue
            use = min(j, k - 1)
            Z[si] = emb[si, use]
            active.append(si)
        act = np.array(active, dtype=np.int32)
        cols = np.array([si * CAPTIONS_PER_SCENE + q for si in active
                         for q in range(CAPTIONS_PER_SCENE)])
        sims = Z[act] @ text[cols].T                       # (n_act, n_act*10)
        for li, si in enumerate(active):
            target_local = li
            for q in range(CAPTIONS_PER_SCENE):
                ci = li * CAPTIONS_PER_SCENE + q
                col = sims[:, ci]
                order = np.argsort(-col, kind="stable")
                r = int(np.where(order == target_local)[0][0])
                global_ci = si * CAPTIONS_PER_SCENE + q
                winner[j, global_ci] = int(active[order[0]])
                srt = col[order[:2]]
                top1[j, global_ci] = float(srt[0])
                margin[j, global_ci] = float(srt[0] - srt[1])
                ent[j, global_ci] = entropy_norm(col)
                rank[j, global_ci] = r
                vec = np.zeros(n, np.float32)
                vec[active] = col
                S[j, active, global_ci] = col
                if j > 0:
                    jsd[j, global_ci] = js_divergence(vec, prev_cols[global_ci])
                prev_cols[global_ci] = vec
    print("逐检查点 gallery 状态重建完成", flush=True)

    # ---- 连续可见性曲线（贡献 ② 主图）：按检查点序号同步 gallery，x 取该时刻平均覆盖率 ----
    curve = []
    for j in range(K_max):
        rows_j = rank[j]
        valid = rows_j < 10 ** 6
        if valid.sum() < 50:
            continue
        covs = []
        for si, scene in enumerate(gallery):
            k = meta[scene]["k"]
            if k == 0:
                continue
            covs.append(float(meta[scene]["cov"][min(j, k - 1)]))
        r1 = float((rows_j[valid] < 1).mean())
        r5 = float((rows_j[valid] < 5).mean())
        curve.append({"checkpoint": j, "mean_coverage": float(np.mean(covs)),
                      "R@1": 100 * r1, "R@5": 100 * r5, "n_query": int(valid.sum())})
    print(f"连续曲线点数 {len(curve)}（覆盖率 {curve[0]['mean_coverage']:.3f} → "
          f"{curve[-1]['mean_coverage']:.3f}）", flush=True)

    # ---- stage 帧 → 当前检查点序号 ----
    stage_frame: dict[str, dict[str, float]] = {}
    for scene in gallery:
        data = json.loads((Path(args.partial_json_dir) / f"{scene}.json").read_text(encoding="utf-8"))
        d = {f"stage{int(round(r['target_absolute_coverage'] * 100))}":
             float(r["source_frame_index"]) for r in data["stages"]}
        d["final"] = float(data["stages"][-1]["source_frame_index"])
        stage_frame[scene] = d

    # ---- 组装样本 ----
    rows = []
    for si, scene in enumerate(gallery):
        m = meta[scene]
        if m["k"] == 0:
            continue
        for st in STAGES:
            tf = stage_frame[scene].get(st)
            if tf is None:
                continue
            valid = np.flatnonzero(m["frame"] <= tf)
            if valid.size == 0:
                continue
            j = int(valid[-1])
            for q in range(CAPTIONS_PER_SCENE):
                ci = si * CAPTIONS_PER_SCENE + q
                y = int(rank[j, ci] >= 1)
                # 轨迹特征
                surv, flips, rrps = 1, 0, []
                trans = 0
                for k2 in range(j - 1, -1, -1):
                    if winner[k2, ci] == winner[j, ci]:
                        surv += 1
                    else:
                        break
                w_now = int(winner[j, ci])
                for k2 in range(max(0, j - 3), j):
                    trans += 1
                    if winner[k2 + 1, ci] != winner[k2, ci]:
                        flips += 1
                    # 计划定义的 RRP：当前 winner 在**历史**检查点 k2 的名次（在线可算）
                    score_w = S[k2, w_now, ci]
                    r_w = int((S[k2, :, ci] > score_w).sum())
                    rr = 1.0 / (r_w + 1)
                    rrps.append(rr)
                flip_rate = flips / trans if trans else 0.0
                # 无历史时（j==0）轨迹特征置中性值，并给模型一个 missing mask
                rrp = float(np.mean(rrps)) if rrps else 0.0
                has_hist = 1.0 if j >= 1 else 0.0
                # winner 是否与上一检查点一致（1.0 = 稳定）
                jac = 0.0
                if j > 0:
                    jac = float(winner[j, ci] == winner[j - 1, ci])
                rows.append({
                    "scene": scene, "stage": st, "q": q, "y": y, "j": j,
                    # 静态
                    "top1": float(top1[j, ci]), "margin": float(margin[j, ci]),
                    "entropy": float(ent[j, ci]),
                    "log_n_obs": float(np.log1p(m["n_obs"][j])),
                    "d_n_obs": float(m["n_obs"][j] - (m["n_obs"][j - 1] if j >= 1 else 0)),
                    "pose_span": float(m["pose"][j]),
                    # 轨迹
                    "survival": float(surv), "flip_rate": float(flip_rate),
                    "rrp": float(rrp), "jsd": float(jsd[j, ci]), "top1_stable": jac,
                    "margin_delta": float(margin[j, ci] - (margin[j - 1, ci] if j >= 1 else 0)),
                    "score_delta": float(top1[j, ci] - (top1[j - 1, ci] if j >= 1 else 0)),
                    "has_history": has_hist,
                })
    print(f"样本数 {len(rows)}（{len({r['scene'] for r in rows})} 场景）", flush=True)

    static_cols = ["top1", "margin", "entropy", "log_n_obs", "d_n_obs", "pose_span"]
    traj_cols = ["survival", "flip_rate", "rrp", "jsd", "top1_stable", "margin_delta",
                 "score_delta", "has_history"]
    X = np.nan_to_num(np.array([[r[c] for c in static_cols + traj_cols] for r in rows], float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([r["y"] for r in rows], int)
    scenes = sorted({r["scene"] for r in rows})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(scenes))
    fold = {scenes[perm[i]]: i % 5 for i in range(len(scenes))}
    g = np.array([fold[r["scene"]] for r in rows])

    def oof(cols_idx):
        risk = np.zeros(len(rows))
        for f in range(5):
            tr, te = g != f, g == f
            if tr.sum() < 20 or te.sum() == 0:
                continue
            clf = LogisticRegression(max_iter=3000, C=0.5)
            clf.fit(X[tr][:, cols_idx], y[tr])
            risk[te] = clf.predict_proba(X[te][:, cols_idx])[:, 1]
        return risk

    r_s = oof(list(range(len(static_cols))))
    r_f = oof(list(range(len(static_cols) + len(traj_cols))))
    a_s, a_f = aurc(y, -r_s), aurc(y, -r_f)

    def risk_at(err: np.ndarray, conf: np.ndarray, cov: float) -> float:
        order = np.argsort(-conf, kind="stable")
        k = max(1, int(round(cov * len(order))))
        return float(err[order][:k].mean())

    print(f"\n{'集合':10s} {'n':>5s} {'AURC(st)':>9s} {'AURC(st+tr)':>12s} {'Δ':>8s} "
          f"{'Risk@50(st→tr)':>16s} {'Risk@70(st→tr)':>16s}")
    stage_of = np.array([r["stage"] for r in rows])
    for tag, mask in [("ALL", np.ones(len(rows), bool))] + \
            [(s, stage_of == s) for s in STAGES]:
        if mask.sum() < 50:
            continue
        print(f"{tag:10s} {int(mask.sum()):5d} {aurc(y[mask], -r_s[mask]):9.4f} "
              f"{aurc(y[mask], -r_f[mask]):12.4f} "
              f"{aurc(y[mask], -r_f[mask]) - aurc(y[mask], -r_s[mask]):+8.4f} "
              f"{risk_at(y[mask], r_s[mask], 0.5):7.3f}→{risk_at(y[mask], r_f[mask], 0.5):6.3f} "
              f"{risk_at(y[mask], r_s[mask], 0.7):7.3f}→{risk_at(y[mask], r_f[mask], 0.7):6.3f}")

    scene_arr = np.array([r["scene"] for r in rows])
    boot = []
    for _ in range(args.bootstrap):
        pick = rng.choice(len(scenes), len(scenes), replace=True)
        idx = np.concatenate([np.flatnonzero(scene_arr == scenes[i]) for i in pick])
        boot.append(aurc(y[idx], -r_f[idx]) - aurc(y[idx], -r_s[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    feat_auc = {c: auc(X[:, i], y) for i, c in enumerate(static_cols + traj_cols)}

    print(f"\nAURC: static {a_s:.4f} | static+traj {a_f:.4f} | Δ {a_f - a_s:+.4f}")
    print(f"paired scene-cluster bootstrap ΔAURC 95% CI [{lo:+.4f}, {hi:+.4f}]")
    print("\n单特征 AUC（0.5 = 随机）:")
    for k, v in sorted(feat_auc.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else 0)):
        print(f"  {k:14s} {v:.3f}")
    verdict = ("TARC 前提成立" if (lo < 0 and hi < 0) else "TARC 前提不成立 → No-Go")
    print(f"\n判决：{verdict}")
    Path(args.out).write_text(json.dumps({
        "n_samples": len(rows), "n_scenes": len(scenes),
        "base_error_rate": float(y.mean()),
        "aurc_static": a_s, "aurc_static_traj": a_f, "delta_aurc": a_f - a_s,
        "delta_ci95": [float(lo), float(hi)], "feature_auc": feat_auc, "verdict": verdict,
        "visibility_curve": curve,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
