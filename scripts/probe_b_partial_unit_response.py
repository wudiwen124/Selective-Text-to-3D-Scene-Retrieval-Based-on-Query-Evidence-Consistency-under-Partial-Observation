"""Probe B：object unit 对**部分可见性**的响应是否具有对象特异性（QES 判据的最后一块）。

计划里的 Probe B 定义（`研究计划 §实验 0.5`）：
  对包含 object o 的场景 i，计算各 stage 的 a_{o,i}^{(t)} = cos(f_T(T(o)), z_i^{(t)})，
  与 voxel visibility r_{o,i}^{(t)} 做 within-(scene,object) 的 Spearman；
  同时用"该场景中不存在的对象"做负对照，减掉它们的平均响应得到 Δa。
  若真实对象与 absent-object 对照的响应没有稳定差异 → Probe B 不通过。

本实现的两个具体选择（与前面的 probe 保持可追溯）：
* `f_T` = **教师文本塔（RoMa BiGRU）**——因为学生的场景嵌入就对齐到这个空间，
  cos 才有意义（CLIP 空间与学生的文本空间不通用）；
* `r_{o,i}^{(t)}` 直接取真实 partial 流水线里的 `visibility_ratio`
  （`outputs/partial/main/<scene>.json` 的 `instance_visibility`）。

同时输出 Probe A 的等价检查（full-scene 的 object presence AUROC），
用来判断"用 BiGRU 编码的短模板是否还带对象语义"——这是 Probe B 有意义的前提。

用法（实例上）：
    python probe_b_partial_unit_response.py --student /root/distill/student_bp_v3b.pt \
      --repo-src /root/t3sr/src --clouds .../cloud_cache.npz --partial-dir .../partial_clouds \
      --partial-json-dir /root/partial_json --teacher-root /root/roma_run \
      --teacher-ckpt /root/distill/roma_sub444_clean_model_best.pth \
      --gallery configs/prototype_scenes.txt --out /root/distill/probe_b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")
COVERAGES = (0.2, 0.4, 0.6, 0.8, 1.0)
TEMPLATES = ("{o}", "a {o}", "a room containing a {o}", "there is a {o} in the room")


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """并列值用平均秩。"""
    if x.size < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(rx @ ry / denom) if denom > 0 else float("nan")


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1)
    return float((ranks[labels == 1].sum() - pos.size * (pos.size + 1) / 2) /
                 (pos.size * neg.size))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--partial-dir", required=True)
    ap.add_argument("--partial-json-dir", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--negatives", type=int, default=5, help="每个 (scene,object) 抽多少个不存在对象做负对照")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student

    teacher_root = Path(args.teacher_root)
    sys.path.insert(0, str(teacher_root / "BiGRU"))
    from lib.vocab import deserialize_vocab
    from lib.datasets.image_caption import process_caption
    from lib.pos_encoder import EncoderText

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    clouds = {k: v for k, v in np.load(args.clouds, allow_pickle=True).items()}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)

    # ---- ① 从 partial 摘要读 visibility，并收集 scene→labels / 覆盖率 ----
    vis: dict[tuple[str, str, float], float] = {}
    scene_labels: dict[str, set[str]] = defaultdict(set)
    for scene in gallery:
        p = Path(args.partial_json_dir) / f"{scene}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data["instance_visibility"]:
            label = row["label"].strip().lower()
            vis[(scene, label, float(row["target_absolute_coverage"]))] = float(row["visibility_ratio"])
            scene_labels[scene].add(label)
    units = sorted({u for s in gallery for u in scene_labels[s]})
    print(f"gallery {n} 场景；出现的 object unit {len(units)} 个；visibility 记录 {len(vis)} 条", flush=True)

    # ---- ② 文本塔：编码 4 个模板 × 每个 unit ----
    ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    opt = ck["opt"]
    vocab = deserialize_vocab(str(teacher_root / "vocab" / "my_data_vocab.json"))
    vocab.add_word("<mask>")
    opt.vocab_size = len(vocab)
    txt = EncoderText(opt, use_bi_gru=True, no_txtnorm=False).to(device)
    txt.load_state_dict(ck["model"][1])
    txt.eval()

    prompts = [t.format(o=u) for u in units for t in TEMPLATES]
    ids = torch.zeros(len(prompts), 500, dtype=torch.long)
    lens = torch.zeros(len(prompts))
    for i, p in enumerate(prompts):
        tok = process_caption(vocab, p)
        ids[i, :len(tok)] = tok
        lens[i] = len(tok)
    U = []
    with torch.no_grad():
        for s in range(0, len(prompts), 25):
            e = txt(ids[s:s + 25].to(device), lens[s:s + 25].to(device), None)
            U.append((e[1] if isinstance(e, tuple) else e).cpu().numpy())
    U = np.concatenate(U, 0).reshape(len(units), len(TEMPLATES), -1)
    U /= np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-12)
    print(f"unit 模板嵌入完成：{U.shape}", flush=True)

    # ---- ③ 学生：各条件场景嵌入 ----
    ck_s = torch.load(args.student, map_location="cpu", weights_only=False)
    point = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, True)
    point.load_state_dict(ck_s["model"])
    point.eval()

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

    Z: dict[str, np.ndarray] = {}
    Z["full"] = encode([np.concatenate([clouds[f"{row_of[s][0]}_xyz"][row_of[s][1], 0],
                                        clouds[f"{row_of[s][0]}_rgb"][row_of[s][1], 0]], -1)
                        for s in gallery])
    for st in STAGES:
        items, sel = [], []
        for gi, s in enumerate(gallery):
            z = np.load(Path(args.partial_dir) / f"{s}.npz")
            if f"{st}_xyz" not in z:
                continue
            items.append(np.concatenate([z[f"{st}_xyz"], z[f"{st}_rgb"]], -1))
            sel.append(gi)
        if items:
            Z[st] = encode(items)
            Z[f"{st}__sel"] = np.array(sel)
    print(f"场景嵌入完成：{sorted(k for k in Z if not k.endswith('__sel'))}", flush=True)

    unit_index = {u: i for i, u in enumerate(units)}

    # ---- ④ Probe A 等价检查（full-scene presence，AUROC）----
    def unit_score(scene_emb: np.ndarray, u: str, template: int | None = None) -> float:
        e = U[unit_index[u]] if template is None else U[unit_index[u], template]
        e = e if e.ndim == 1 else e.mean(0)
        e = e / max(np.linalg.norm(e), 1e-12)
        v = scene_emb / max(np.linalg.norm(scene_emb), 1e-12)
        return float(v @ e)

    presence_scores, presence_labels = [], []
    for gi, s in enumerate(gallery):
        for u in units:
            presence_scores.append(unit_score(Z["full"][gi], u))
            presence_labels.append(1 if u in scene_labels[s] else 0)
    probe_a = auroc(np.array(presence_scores), np.array(presence_labels))
    print(f"Probe A（BiGRU 短模板 vs full-scene presence）AUROC = {probe_a:.3f}", flush=True)

    # ---- ⑤ Probe B：Δa vs visibility ----
    rng = np.random.default_rng(0)
    records = []
    for st, cov in zip(STAGES, COVERAGES):
        if st not in Z:
            continue
        sel = [int(x) for x in Z[f"{st}__sel"]]
        for gi in sel:
            scene = gallery[gi]
            emb = Z[st][sel.index(gi)]
            present = sorted(scene_labels[scene])
            absent = [u for u in units if u not in scene_labels[scene]]
            if not present or not absent:
                continue
            neg_pool = rng.choice(len(absent), min(args.negatives, len(absent)), replace=False)
            neg_score = float(np.mean([unit_score(emb, absent[i]) for i in neg_pool]))
            for u in present:
                r = vis.get((scene, u, cov))
                if r is None:
                    continue
                a = unit_score(emb, u)
                records.append({"scene": scene, "unit": u, "stage": st, "coverage": cov,
                                "a": a, "neg": neg_score, "delta": a - neg_score,
                                "visibility": r})
    print(f"Probe B 记录：{len(records)} 条 (scene,unit,stage)", flush=True)

    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        by_pair[(r["scene"], r["unit"])].append(r)
    rhos_vis, rhos_delta = [], []
    for key, rows in by_pair.items():
        if len(rows) < 3:
            continue
        vis_arr = np.array([r["visibility"] for r in rows])
        a_arr = np.array([r["a"] for r in rows])
        d_arr = np.array([r["delta"] for r in rows])
        rho_v = spearman(vis_arr, a_arr)
        rho_d = spearman(vis_arr, d_arr)
        if not np.isnan(rho_v):
            rhos_vis.append(rho_v)
        if not np.isnan(rho_d):
            rhos_delta.append(rho_d)

    def summarize(name: str, arr: list[float]) -> dict:
        if not arr:
            return {"n": 0}
        a = np.array(arr)
        return {"n": len(a), "mean_rho": float(a.mean()), "median_rho": float(np.median(a)),
                "share_positive": float((a > 0).mean()), "share_negative": float((a < 0).mean())}

    summary = {"probe_a_auroc_full": probe_a,
               "n_units": len(units), "n_records": len(records),
               "spearman_visibility_vs_a": summarize("a", rhos_vis),
               "spearman_visibility_vs_delta": summarize("delta", rhos_delta)}

    # 负对照检验：present 对象的 a 是否显著高于 absent 对象的均值
    deltas = np.array([r["delta"] for r in records])
    summary["delta_mean"] = float(deltas.mean())
    summary["delta_share_positive"] = float((deltas > 0).mean())

    # 分箱响应曲线
    bins = [(0.0, 0.05), (0.05, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
    curve = []
    for lo, hi in bins:
        vals = [r["delta"] for r in records if lo <= r["visibility"] < hi]
        if vals:
            curve.append({"bin": f"[{lo},{hi})", "n": len(vals),
                          "mean_delta": float(np.mean(vals))})
    summary["visibility_binned_delta"] = curve

    print(json.dumps(summary, ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps({"summary": summary, "records": records},
                                         ensure_ascii=False), encoding="utf-8")
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
