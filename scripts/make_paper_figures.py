"""生成论文主图 Fig.1–Fig.7（输出到 `paper/figures/`，PDF + PNG）。

图与数据来源：
  Fig.1 running example   同一 query、同一预算（2048 点）下三种观测方式
  Fig.2 protocol          数据链与评测流程示意
  Fig.3 observation curve 四条件 × 五 stage 的 R@1（scene-cluster bootstrap CI）
  Fig.4 decomposition     噪声代价（clean−stage）与区域代价（rand−clean）
  Fig.5 continuous curve  28 个因果检查点上的 R@K vs 覆盖率
  Fig.6 error taxonomy    正确 / 标注缺口 / 真实失败 / 观测诱发 的构成
  Fig.7 risk-coverage     按 top-1 置信度接收时的风险–覆盖率曲线

（编号即论文中的出现顺序：诊断 I 用 3–5，诊断 II 用 6，诊断 III 用 7。）

用法：python scripts/make_paper_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, FancyBboxPatch

try:  # Windows 控制台默认 GBK，中文/音标会炸
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")
STAGE_LABEL = {"stage20": "20%", "stage40": "40%", "stage60": "60%",
               "stage80": "80%", "final": "end"}
# Okabe–Ito 色盲安全配色
C = {"full": "#000000", "stage": "#D55E00", "clean": "#0072B2", "rand": "#009E73",
     "grey": "#999999", "accent": "#CC79A7", "yellow": "#E69F00", "sky": "#56B4E9"}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 6.8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.5, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name: str, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def gallery_split_map() -> dict[str, str]:
    """从 configs/prototype_scenes.txt 读 scene_id -> split（train/val）。"""
    out: dict[str, str] = {}
    for line in (ROOT / "configs" / "prototype_scenes.txt").read_text(
            encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


def r1_ci(ranks: np.ndarray, scenes: np.ndarray, n_boot: int = 500, seed: int = 0,
          correct: np.ndarray | None = None):
    """scene-cluster bootstrap 的 R@1 点估计与 95% CI（单位：%）。

    ``correct`` 给定时按它当命中指示（多抽次条件用逐 query 命中率均值，>0.5 记为命中）。
    """
    if correct is None:
        correct = (np.asarray(ranks) < 1).astype(float)
    correct = np.asarray(correct, dtype=float)
    uniq = np.unique(scenes)
    rng = np.random.default_rng(seed)
    point = 100.0 * float(correct.mean())
    groups = [np.flatnonzero(scenes == s) for s in uniq]
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([groups[i] for i in pick])
        boot.append(100.0 * float(correct[idx].mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Fig.1  running example
# --------------------------------------------------------------------------- #
def _cube_limits(*clouds) -> tuple[np.ndarray, np.ndarray]:
    """所有面板共用的坐标范围（以三朵云的并集为准），保证三面板等比例可比。"""
    pts = np.concatenate([c[:, :3] for c in clouds], 0)
    lo, hi = pts.min(0), pts.max(0)
    return lo, hi


def fig1_running_example(dump: dict, outdir: Path) -> None:
    """挑"最戏剧化"的 query：完整必对、同覆盖率散点对照仍对，轨迹观测却排到最远。"""
    gallery = [str(s) for s in dump["gallery_scenes"]]
    ranks_f, qf = dump["ranks_full"], dump["queries_full"]
    ranks_s, qs = dump["ranks_stage60"], dump["queries_stage60"]
    # 统一 dump 里同覆盖率对照是 scat（每场景 5 抽）；示例图取第 1 抽
    rkey = "scat1_60" if "ranks_scat1_60" in dump else "rand60"
    ranks_r, qr = dump[f"ranks_{rkey}"], dump[f"queries_{rkey}"]
    isf = {int(q): i for i, q in enumerate(qf)}
    iss = {int(q): i for i, q in enumerate(qs)}
    isr = {int(q): i for i, q in enumerate(qr)}
    cand = [int(q) for q in qf
            if int(q) in iss and int(q) in isr
            and ranks_f[isf[int(q)]] < 1
            and ranks_s[iss[int(q)]] >= 1
            and ranks_r[isr[int(q)]] < 1]
    if cand:
        pick = int(max(cand, key=lambda q: ranks_s[iss[q]]))
    else:  # 兜底：只要求完整能对
        pick = int(next((int(q) for q in qf if ranks_f[isf[int(q)]] < 1), int(qf[0])))
    scene = gallery[pick // CAPTIONS_PER_SCENE]

    clouds = np.load(ROOT / "data" / "interim" / "cloud_cache.npz", allow_pickle=True)
    split = gallery_split_map().get(scene, "train")
    if scene not in [str(s) for s in clouds[f"{split}_scenes"]]:  # 兜底：两侧都找
        split = "val" if split == "train" else "train"
    row = [str(s) for s in clouds[f"{split}_scenes"]].index(scene)
    full = np.concatenate([clouds[f"{split}_xyz"][row, 0], clouds[f"{split}_rgb"][row, 0]], -1)
    part = np.load(ROOT / "data" / "processed" / "partial_clouds" / f"{scene}.npz")
    rnd = np.load(ROOT / "data" / "processed" / "rand_region" / f"{scene}.npz")
    part60 = np.concatenate([part["stage60_xyz"], part["stage60_rgb"]], -1)
    rnd_key = "scat1_60_xyz" if rkey == "scat1_60" else "rand60_xyz"
    if rnd_key in rnd:
        rand60 = np.concatenate([rnd[rnd_key], rnd[rnd_key.replace("_xyz", "_rgb")]], -1)
    else:                                   # 回退：打包的 region_variants
        packed = np.load(ROOT / "data" / "processed" / "region_variants_packed.npy",
                         mmap_mode="r")
        keys = json.loads((ROOT / "data" / "processed" / "region_variants_packed.keys.json")
                          .read_text(encoding="utf-8"))["keys"]
        rand60 = np.asarray(packed[gallery.index(scene), keys.index(rkey)])
    print(f"  [fig1] query={pick} scene={scene} split={split} ranks "
          f"full/partial/random = {int(ranks_f[isf[pick]]) + 1}/"
          f"{int(ranks_s[iss[pick]]) + 1}/{int(ranks_r[isr[pick]]) + 1}")

    panels = [("Full scene", "2048 pts · whole mesh", full, int(ranks_f[isf[pick]]), C["full"]),
              ("Trajectory partial (stage 60%)", "2048 pts · contiguous", part60,
               int(ranks_s[iss[pick]]), C["stage"]),
              ("Scattered control (60%)", "2048 pts · scattered", rand60,
               int(ranks_r[isr[pick]]), C["rand"])]
    lo, hi = _cube_limits(full, part60, rand60)
    span = np.maximum(hi - lo, 1e-6)
    aspect = span / span.max()
    fig = plt.figure(figsize=(7.2, 2.7))
    for k, (title, sub, pts, rank, col) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.8,
                   c=np.clip(pts[:, 3:6], 0, 1), marker=".", linewidths=0, alpha=0.95)
        for setter, bounds in ((ax.set_xlim, (lo[0], hi[0])), (ax.set_ylim, (lo[1], hi[1])),
                               (ax.set_zlim, (lo[2], hi[2]))):
            setter(*bounds)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_ticklabels([])
            axis.set_ticks([])
            axis.pane.set_facecolor((1, 1, 1, 0))
            axis.pane.set_edgecolor("#bbbbbb")
            axis.line.set_color("#bbbbbb")
        ax.set_box_aspect(tuple(aspect))
        ax.view_init(elev=16, azim=-62)
        ax.grid(False)
        ax.set_title(f"{title}\n{sub}\nrank {rank + 1} "
                     f"({'correct' if rank < 1 else 'wrong'})",
                     fontsize=7.6, color=col, pad=0)
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.02)
    fig.suptitle("Same query, same budget (2048 points): what you see matters, "
                 "not how much", fontsize=9, y=1.06)
    save(fig, "fig1_running_example", outdir)


# --------------------------------------------------------------------------- #
# Fig.2  protocol
# --------------------------------------------------------------------------- #
def fig2_protocol(outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, text, fc="#f4f4f4", ec="#444444", fs=7.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                    linewidth=0.7, facecolor=fc, edgecolor=ec))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.add_patch(FancyArrow(x1, y1, x2 - x1, y2 - y1, width=0.006,
                                head_width=0.035, head_length=0.018,
                                length_includes_head=True, color=color, linewidth=0.6))

    # 第一行：数据构造链（左→右）
    y1, h1 = 0.60, 0.34
    w, gap = 0.152, 0.022
    xs = [0.008 + i * (w + gap) for i in range(6)]
    box(xs[0], y1, w, h1, "ScanNet\n.sens (RGB-D)\nmesh + annotations", fs=6.6)
    box(xs[1], y1, w, h1, "frame sampling\n(stride 20)\n+ back-projection", fs=6.6)
    box(xs[2], y1, w, h1, "5 cm voxel\naccumulation\n(deterministic)", fs=6.6)
    box(xs[3], y1, w, h1, "5 coverage stages\n20 / 40 / 60 / 80 / end\n"
                          "+ causal ckpts\n($\\Delta$=10 frames)",
        fc="#fdece1", ec=C["stage"], fs=6.6)
    box(xs[4], y1, w, h1, "4 observation\nconditions\n(all 2048 points)",
        fc="#eef7f1", ec=C["rand"], fs=6.6)
    box(xs[5], y1, w, h1, "gallery-relative\nretrieval\n(Text$\\rightarrow$Scene)",
        fc="#f7f7f7", fs=6.6)
    for i in range(5):
        arrow(xs[i] + w, y1 + h1 / 2, xs[i + 1], y1 + h1 / 2)

    # 第二行：支撑信息
    y2, h2 = 0.12, 0.30
    box(xs[0], y2, 2 * w + gap, h2,
        "gallery: 150 scenes   ·   queries: 1500\n"
        "usable 24.5%   ·   audit $M$, $|C_{ann}|$, $D_{abs}$, $D_{pct}$",
        fc="#fbeaf1", ec=C["accent"], fs=6.2)
    box(xs[2], y2, 4 * w + 3 * gap, h2,
        "diagnostics:  four-condition curves  ·  noise vs. region decomposition  ·  "
        "1200+ causal checkpoints\n"
        "error taxonomy  ·  selective risk  ·  causal probes (A/B/C)  ·  trajectory reliability",
        fc="#f7f7f7", fs=6.6)
    arrow(xs[0] + w, y1, xs[0] + w, y2 + h2, color="#777777")
    arrow(xs[3] + w / 2, y1, xs[3] + w / 2, y2 + h2)
    save(fig, "fig2_protocol", outdir)


# --------------------------------------------------------------------------- #
# Fig.3  observation curve
# --------------------------------------------------------------------------- #
def fig3_observation_curve(dump: dict, outdir: Path) -> None:
    gallery = np.array([str(s) for s in dump["gallery_scenes"]])
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    xs = np.arange(len(STAGES))
    for cond, lab, col, marker in (("scat", "scattered subset (same coverage)", C["rand"], "^"),
                                   ("clean", "trajectory region, clean", C["clean"], "v"),
                                   ("stage", "trajectory partial (real)", C["stage"], "o")):
        ys, errs = [], []
        for st in STAGES:
            suf = "final" if st == "final" else st[5:]
            if cond == "stage":
                keys = [st if f"ranks_{st}" in dump else f"stage{suf}"]
            elif cond == "clean":
                keys = [f"clean{suf}"]
            else:                     # 同覆盖率对照：5 抽取逐 query 命中率均值
                keys = [f"scat{r}_{suf}" for r in range(1, 6)
                        if f"ranks_scat{r}_{suf}" in dump] or [f"rand{suf}"]
            q = dump[f"queries_{keys[0]}"]
            scenes = gallery[np.asarray(q, dtype=int) // CAPTIONS_PER_SCENE]
            hit = np.zeros(len(q))
            for k in keys:
                r = np.asarray(dump[f"ranks_{k}"], float)
                qk = np.asarray(dump[f"queries_{k}"], int)
                if not np.array_equal(qk, np.asarray(q, int)):
                    pos = {int(x): i for i, x in enumerate(qk)}
                    r = r[[pos[int(x)] for x in np.asarray(q, int)]]
                hit += (r < 1)
            hit /= len(keys)
            # 逐 query 命中率直接当"期望命中"，点估计 = 5 抽次平均 R@1（与 Table 11 同口径）
            m, lo, hi = r1_ci(np.zeros(len(hit)), scenes, correct=hit)
            ys.append(m)
            errs.append([m - lo, hi - m])
        errs = np.array(errs).T
        ax.errorbar(xs, ys, yerr=errs, label=lab, color=col, marker=marker,
                    markersize=3.5, linewidth=1.1, capsize=2, elinewidth=0.7)

    m, lo, hi = r1_ci(np.asarray(dump["ranks_full"]),
                      gallery[np.asarray(dump["queries_full"], dtype=int) // CAPTIONS_PER_SCENE])
    ax.axhspan(lo, hi, color=C["full"], alpha=0.15, linewidth=0)
    ax.axhline(m, color=C["full"], linewidth=1.1, linestyle="--")
    handles, labels = ax.get_legend_handles_labels()
    handles.insert(0, Line2D([], [], color=C["full"], linestyle="--", linewidth=1.1))
    labels.insert(0, "full scene")
    ax.set_xticks(xs)
    ax.set_xticklabels([STAGE_LABEL[s] for s in STAGES])
    ax.set_xlabel("trajectory progress (mesh coverage)")
    ax.set_ylabel("Text$\\rightarrow$Scene R@1 (%)")
    ax.set_ylim(0, 14)
    ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=6.4)
    save(fig, "fig3_observation_curve", outdir)


# --------------------------------------------------------------------------- #
# Fig.4  decomposition (noise vs. region)
# --------------------------------------------------------------------------- #
def load_curve(path: str) -> dict[str, dict]:
    rows = list(csv.DictReader((ROOT / "outputs" / "tables" / path).open(encoding="utf-8")))
    return {r["condition"]: r for r in rows}


def fig4_decomposition(outdir: Path) -> None:
    # 这张图刻意保留**旧的、未匹配的**对照口径（B0 之前那次评测）：它展示的是
    # "用没有匹配空间形态/采样流程的对照做分解会得出什么"，正文明确说它不算证据。
    curve = load_curve("legacy_unmatched_curve_v3b.csv")
    groups = [("stage20", "20%"), ("stage40", "40%"), ("stage60", "60%"),
              ("stage80", "80%"), ("final", "end")]
    labels, noise, region = [], [], []
    for st, lab in groups:
        suf = "final" if st == "final" else st[5:]
        r_stage = float(curve[st]["R@1"])
        r_clean = float(curve[f"clean{suf}"]["R@1"])
        r_rand = float(curve[f"rand{suf}"]["R@1"])
        labels.append(lab)
        noise.append(r_clean - r_stage)      # 传感器噪声代价
        region.append(r_rand - r_clean)      # 区域选择代价（随机区域更好为正）

    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x - w / 2, noise, w, label="sensor noise\n(clean $-$ trajectory)",
           color=C["clean"])
    ax.bar(x + w / 2, region, w, label="region choice\n(random $-$ clean)",
           color=C["rand"])
    ax.axhline(0, color="#444444", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("mesh coverage")
    ax.set_ylabel("$\\Delta$R@1 (points)")
    ax.set_ylim(-2.4, 6.4)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    save(fig, "fig4_decomposition", outdir)


# --------------------------------------------------------------------------- #
# Fig.5  continuous causal checkpoints
# --------------------------------------------------------------------------- #
def fig5_continuous(curve: list[dict], coarse: list[dict], outdir: Path) -> None:
    """连续可见性曲线。主曲线用 Δ=2 检查点（覆盖 9%→85%），
    虚线为 Δ=10 的旧曲线（24%→84%），两者在重叠区间互相印证。"""
    def binned(cur: list[dict], width: float = 5.0):
        """按覆盖率等宽分箱取均值：单个检查点的 R@1 标准误约 ±1.2pp，
        直接连 140 个点会把采样噪声画成"波动"。"""
        cov = np.array([c["mean_coverage"] for c in cur]) * 100
        r1 = np.array([c["R@1"] for c in cur])
        r5 = np.array([c["R@5"] for c in cur])
        xs, y1, y5 = [], [], []
        for lo in np.arange(width, 95.0, width):
            m = (cov >= lo) & (cov < lo + width)
            if not m.any():
                continue
            xs.append(cov[m].mean())
            y1.append(r1[m].mean())
            y5.append(r5[m].mean())
        return np.array(xs), np.array(y1), np.array(y5)

    cov, r1, r5 = binned(curve)
    cov_c = np.array([c["mean_coverage"] for c in coarse]) * 100
    r1_c = np.array([c["R@1"] for c in coarse])
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    raw_cov = np.array([c["mean_coverage"] for c in curve]) * 100
    ax.plot(raw_cov, [c["R@1"] for c in curve], color=C["stage"], linewidth=0.5,
            alpha=0.35)
    ax.plot(raw_cov, [c["R@5"] for c in curve], color=C["sky"], linewidth=0.5, alpha=0.35)
    ax.plot(cov_c, r1_c, color=C["grey"], linestyle="--", linewidth=0.9, alpha=0.9,
            label="R@1 ($\\Delta$=10, replication)")
    ax.plot(cov, r5, color=C["sky"], marker="s", markersize=2.6, linewidth=1.1,
            label="R@5 ($\\Delta$=2)")
    ax.plot(cov, r1, color=C["stage"], marker="o", markersize=2.8, linewidth=1.2,
            label="R@1 ($\\Delta$=2)")
    ax.set_xlabel("mean observed mesh coverage (%)")
    ax.set_ylabel("Text$\\rightarrow$Scene recall (%)")
    ax.set_xlim(5, 90)
    ax.set_ylim(0, 25)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left",
              title=f"{len(curve)} checkpoints, 5%-coverage bins", title_fontsize=6.4)
    save(fig, "fig5_continuous_curve", outdir)


# --------------------------------------------------------------------------- #
# Fig.6  risk–coverage
# --------------------------------------------------------------------------- #
def fig7_risk_coverage(dump: dict, outdir: Path) -> None:
    """左：risk–coverage + 随机接受/理想排序参照；右：gap closed（离随机多远）。"""
    import json as _json
    ref_path = ROOT / "outputs" / "tables" / "reliability_references_v3b.json"
    ref = _json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5))
    ax = axes[0]
    conds = [("full", "full", C["full"]), ("clean60", "clean 60%", C["clean"]),
             ("stage60", "partial 60%", C["stage"]), ("stage20", "partial 20%", C["accent"])]
    for key, lab, col in conds:
        r = np.asarray(dump[f"ranks_{key}"])
        conf = np.asarray(dump[f"top1_{key}"])
        order = np.argsort(-conf, kind="stable")
        err = (r[order] >= 1).astype(float)
        cov = np.arange(1, len(err) + 1) / len(err)
        risk = np.cumsum(err) / np.arange(1, len(err) + 1)
        ax.plot(100 * cov, 100 * risk, color=col, linewidth=1.1, label=lab)
        if key in ("full", "stage20"):        # 该条件的随机接受参照
            ax.axhline(100 * err.mean(), color=col, linestyle=":", linewidth=0.8, alpha=0.8)
            ax.plot([], [], color=col, linestyle=":", linewidth=0.8,
                    label=f"random acceptance ({lab})")
        if key == "stage20":                  # 理想排序参照（仅画一次）
            n, k = len(err), int(err.sum())
            idx = np.arange(1, n + 1)
            ax.plot(100 * idx / n, 100 * np.maximum(0, idx - (n - k)) / idx,
                    color="#bbbbbb", linestyle="--", linewidth=0.9, label="ideal ordering")
    ax.set_xlabel("coverage (% accepted,\nmost confident first)")
    ax.set_ylabel("selective risk (error rate, %)")
    ax.set_ylim(60, 100)
    ax.legend(frameon=False, fontsize=5.6, loc="center right")
    ax.set_title("(a) confidence vs. references", fontsize=7.5)

    ax2 = axes[1]
    keys = [k for k, _, _ in conds if k in ref]
    vals = [100 * ref[k]["gap_closed"] for k in keys]
    labels = [lab for k, lab, _ in conds if k in ref]
    cols = [col for k, _, col in conds if k in ref]
    ax2.bar(np.arange(len(keys)), vals, 0.6, color=cols)
    ax2.set_xticks(np.arange(len(keys)))
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=6.2)
    ax2.set_ylabel("gap closed (%)\n0 = random, 100 = ideal", fontsize=7)
    ax2.set_ylim(0, 35)
    ax2.set_title("(b) how much confidence helps", fontsize=7.5)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.6, f"{v:.0f}", ha="center", fontsize=6.2)
    save(fig, "fig7_risk_coverage", outdir)


# --------------------------------------------------------------------------- #
# Fig.8  region controls under the microscope（B1.4 核查图）
# --------------------------------------------------------------------------- #
def fig8_region_controls(outdir: Path, scenes_in: tuple[str, ...] = ("scene0001_00",
                                                                    "scene0593_00"),
                         draw: int = 1) -> None:
    """同一个 2048 点预算下的三个条件：轨迹 / 同覆盖率连续块 / 同覆盖率散点。

    这不是"结果图"，是**核查图**：每个场景三行，用完全相同的坐标范围与灰色完整场景
    作底。读者可以自己看"连续小块"和"铺满场景"差在哪里，以及覆盖率升高后
    两者是否还分得开（实测 20% 档中位半径 0.28 vs 0.57，80% 档 0.52 vs 0.57）。
    """
    packed = np.load(ROOT / "data" / "processed" / "region_variants_packed.npy",
                     mmap_mode="r")
    meta = json.loads((ROOT / "data" / "processed" / "region_variants_packed.keys.json")
                      .read_text(encoding="utf-8"))
    keys, scenes = meta["keys"], [str(s) for s in meta["scenes"]]
    clouds = np.load(ROOT / "data" / "interim" / "cloud_cache.npz", allow_pickle=True)
    split_map = gallery_split_map()
    stages = ("20", "40", "60", "80", "final")

    def full_scene(scene: str) -> np.ndarray:
        split = split_map.get(scene, "train")
        if scene not in [str(s) for s in clouds[f"{split}_scenes"]]:
            split = "val" if split == "train" else "train"
        row = [str(s) for s in clouds[f"{split}_scenes"]].index(scene)
        return np.concatenate([clouds[f"{split}_xyz"][row, 0],
                               clouds[f"{split}_rgb"][row, 0]], -1)

    fulls = {s: full_scene(s) for s in scenes_in}
    lo, hi = _cube_limits(*fulls.values())
    span = np.maximum(hi - lo, 1e-6)
    aspect = span / span.max()

    rows = []
    for scene in scenes_in:
        gi = scenes.index(scene)
        part = np.load(ROOT / "data" / "processed" / "partial_clouds" / f"{scene}.npz")
        traj = [np.asarray(part["final_xyz"] if st == "final" else part[f"stage{st}_xyz"])
                for st in stages]
        contig = [np.asarray(packed[gi, keys.index(f"contig{draw}_{st}")])[:, :3]
                  for st in stages]
        scat = [np.asarray(packed[gi, keys.index(f"scat{draw}_{st}")])[:, :3]
                for st in stages]
        rows += [(scene, "trajectory\n(real scan)", C["stage"], traj),
                 (scene, "contiguous\n(same coverage)", C["clean"], contig),
                 (scene, "scattered\n(same coverage)", C["rand"], scat)]

    n_rows = len(rows)
    fig = plt.figure(figsize=(7.2, 1.45 * n_rows + 0.5))
    for r, (scene, label, col, series) in enumerate(rows):
        bg = fulls[scene][:: max(1, len(fulls[scene]) // 5000)]
        for c, st in enumerate(stages):
            ax = fig.add_subplot(n_rows, 5, r * 5 + c + 1, projection="3d")
            ax.scatter(bg[:, 0], bg[:, 1], bg[:, 2], s=0.2, c="#dcdcdc",
                       marker=".", linewidths=0, alpha=0.5, rasterized=True)
            pts = series[c]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.6, c=col,
                       marker=".", linewidths=0, alpha=0.95, rasterized=True)
            for setter, bounds in ((ax.set_xlim, (lo[0], hi[0])),
                                   (ax.set_ylim, (lo[1], hi[1])),
                                   (ax.set_zlim, (lo[2], hi[2]))):
                setter(*bounds)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_ticklabels([])
                axis.set_ticks([])
                axis.pane.set_facecolor((1, 1, 1, 0))
                axis.pane.set_edgecolor("#cccccc")
                axis.line.set_color("#cccccc")
            ax.set_box_aspect(tuple(aspect))
            ax.view_init(elev=16, azim=-62)
            ax.grid(False)
            if r == 0:
                ax.set_title("end" if st == "final" else STAGE_LABEL[f"stage{st}"],
                             fontsize=7.5, pad=-2)
            if c == 0:
                ax.text2D(-0.16, 0.5, label, transform=ax.transAxes, rotation=90,
                          va="center", ha="center", fontsize=6.4, color=col)
                ax.text2D(-0.62, 0.5, scene, transform=ax.transAxes, rotation=90,
                          va="center", ha="center", fontsize=6.4, color="#444444")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.965, bottom=0.005,
                        wspace=0.0, hspace=0.02)
    save(fig, "fig8_region_controls", outdir)


# --------------------------------------------------------------------------- #
# Fig.6  error taxonomy
# --------------------------------------------------------------------------- #
def fig6_taxonomy(outdir: Path) -> None:
    stages = ("stage20", "stage60", "final")
    data = {st: json.loads((ROOT / "outputs" / "tables" /
                            f"v3b_{st}_error_taxonomy.json").read_text(encoding="utf-8"))
            for st in stages}
    labs = ["correct", "not fully supported\nby annotations", "genuine retrieval\nfailure",
            "observation-induced"]
    cols = ["#bbbbbb", C["accent"], "#666666", C["stage"]]
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    x = np.arange(len(stages))
    bottom = np.zeros(len(stages))
    for k, lab in enumerate(labs):
        vals = []
        for st in stages:
            d = data[st]
            if k == 0:
                vals.append(100.0 * d["n_correct"] / d["n_query_total"])
            elif k == 1:
                vals.append(next(t["pct_of_all"] for t in d["taxonomy"]
                                 if t["category"].startswith("L1 not_groundable")))
            elif k == 2:
                vals.append(next(t["pct_of_all"] for t in d["taxonomy"]
                                 if t["category"].startswith("L4")))
            else:
                vals.append(next(t["pct_of_all"] for t in d["taxonomy"]
                                 if t["category"].startswith("L3 observation")))
        vals = np.array(vals)
        ax.bar(x, vals, 0.6, bottom=bottom, label=lab, color=cols[k],
               edgecolor="white", linewidth=0.4)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["20%", "60%", "end"])
    ax.set_xlabel("trajectory progress")
    ax.set_ylabel("share of queries (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncols=2, columnspacing=1.0)
    save(fig, "fig6_taxonomy", outdir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(ROOT / "outputs" / "distill" / "dump_unified_v3b.npz"))
    ap.add_argument("--stats", default=str(ROOT / "outputs" / "tables" / "v3b_bootstrap_stats.json"))
    ap.add_argument("--pretest", default=str(ROOT / "outputs" / "distill" / "tarc_pretest_bp_v3b.json"))
    ap.add_argument("--pretest-fine",
                    default=str(ROOT / "outputs" / "distill" / "tarc_pretest_bp_v3b_d2.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "paper" / "figures"))
    args = ap.parse_args()

    setup()
    outdir = Path(args.out_dir)
    dump = dict(np.load(args.dump, allow_pickle=True))
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    pretest = json.loads(Path(args.pretest).read_text(encoding="utf-8"))
    pretest_fine = json.loads(Path(args.pretest_fine).read_text(encoding="utf-8"))
    print("生成主图：")
    fig1_running_example(dump, outdir)
    fig2_protocol(outdir)
    fig3_observation_curve(dump, outdir)
    fig4_decomposition(outdir)
    fig5_continuous(pretest_fine["visibility_curve"], pretest["visibility_curve"], outdir)
    fig6_taxonomy(outdir)
    fig7_risk_coverage(dump, outdir)
    fig8_region_controls(outdir)
    print(f"\n全部写入 {outdir}")


if __name__ == "__main__":
    main()
