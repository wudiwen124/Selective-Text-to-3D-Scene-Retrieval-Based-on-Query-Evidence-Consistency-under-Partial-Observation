"""Unit-Semantic Probe A / B / C 的框架与统计实现。

对应研究计划的实验 0.5：在构造 unit consensus 之前，先验证 text tower 对 object
unit 是否真的具有可用语义。三个 probe 的判据与阈值必须在 train split 上固定，
test 只做一次最终评估。

本模块只依赖 numpy，不绑定任何具体 backbone —— backbone 通过 ``ProbeBackbone``
接口注入，因此同一套代码可以先接 B_zero / 冒烟 backbone，第 4 周直接换成 B_full。

Probe 定义（与计划一致）：

* **A**：per-object 的 presence AUROC/AP。标签 $y_i^{(o)}=\\mathbb I[o\\in\\mathcal O(P_i)]$，
  分数 $a_{o,i}=\\cos(f_T(T(o)), z_i)$。只回答"object prompt 是否至少携带对象存在
  语义"，必要但不充分。
* **B**：partial visibility 响应。对包含 object $o$ 的场景，检验
  $\\Delta a_{o,i}^{(t)}=a_{o,i}^{(t)}-\\frac1K\\sum_k a_{o^-_k,i}^{(t)}$ 与真实 voxel
  visibility $r_{o,i}^{(t)}$ 的 Spearman 相关。需要**部分场景的 backbone 特征**，
  因此必须等 B_full（或任何点云编码器）就位才能跑真数据。
* **C**：candidate-internal incremental signal。在 annotation-matched candidate set
  内计算 $\\bar a_i(q)=\\frac1M\\sum_m \\tilde a_{m,i}$ 的 pairwise 排序正确率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class ProbeBackbone(Protocol):
    """unit probe 需要的最小接口。"""

    def scene_embedding(self, scene_id: str) -> np.ndarray:
        ...

    def unit_embedding(self, unit: str) -> np.ndarray:
        ...


@dataclass
class EmbeddingBackbone:
    """由离线抽取好的 scene / unit 特征直接构造 backbone。"""

    scene_ids: list[str]
    scene_embeddings: np.ndarray
    units: list[str]
    unit_embeddings: np.ndarray  # (U, D)，使用选定的 prompt 模板

    def __post_init__(self) -> None:
        self._scene_index = {scene: i for i, scene in enumerate(self.scene_ids)}
        self._unit_index = {unit: i for i, unit in enumerate(self.units)}
        norm = np.linalg.norm(self.scene_embeddings, axis=1, keepdims=True)
        self.scene_embeddings = self.scene_embeddings / np.maximum(norm, 1e-8)
        unit_norm = np.linalg.norm(self.unit_embeddings, axis=1, keepdims=True)
        self.unit_embeddings = self.unit_embeddings / np.maximum(unit_norm, 1e-8)

    def scene_embedding(self, scene_id: str) -> np.ndarray:
        return self.scene_embeddings[self._scene_index[scene_id]]

    def unit_embedding(self, unit: str) -> np.ndarray:
        return self.unit_embeddings[self._unit_index[unit]]


class RandomScoreBackbone:
    """负对照：分数与任何语义无关，用于确认统计管线在无信号时给出 AUROC≈0.5。"""

    def __init__(self, scene_ids: Sequence[str], units: Sequence[str], seed: int = 0):
        rng = np.random.default_rng(seed)
        self._scene = {s: rng.normal(size=16) for s in scene_ids}
        self._unit = {u: rng.normal(size=16) for u in units}

    def scene_embedding(self, scene_id: str) -> np.ndarray:
        return self._scene[scene_id]

    def unit_embedding(self, unit: str) -> np.ndarray:
        return self._unit[unit]


class OracleEmbeddingBackbone:
    """正对照：用标签构造 embedding，使 cos 恰好编码"对象是否存在"。

    unit 用 one-hot 向量，scene 用其包含 unit 的 one-hot 之和。这样
    cos(unit, scene) = 1/sqrt(|scene units|) > 0 当且仅当对象存在，
    因此 Probe A 的 AUROC 必须为 1.0 —— 用来验证统计实现本身没有 bug。

    注意：场景的原始标签必须经 ``lexicon`` 归到单复数代表元，否则
    GT 写 ``cabinets`` 而 unit 是 ``cabinet`` 时会被漏掉，oracle 就不再有
    AUROC=1.0 这个不变式（2026-09-26 靠这条不变式发现了遗漏）。
    """

    def __init__(
        self, scene_labels: dict[str, set[str]], units: Sequence[str], lexicon=None
    ):
        self.units = list(units)
        self._index = {u: i for i, u in enumerate(self.units)}
        self._scene = {}
        for scene, labels in scene_labels.items():
            vector = np.zeros(len(self.units), dtype=np.float64)
            for label in labels:
                key = lexicon.rep_of.get(label, label) if lexicon is not None else label
                if key in self._index:
                    vector[self._index[key]] = 1.0
            self._scene[scene] = vector

    def unit_embedding(self, unit: str) -> np.ndarray:
        vector = np.zeros(len(self.units), dtype=np.float64)
        if unit in self._index:
            vector[self._index[unit]] = 1.0
        return vector

    def scene_embedding(self, scene_id: str) -> np.ndarray:
        return self._scene[scene_id]


class OracleScoreBackbone:
    """正对照：直接返回标签本身，用于验证统计实现（AUROC 必须为 1）。"""

    def __init__(self, scene_labels: dict[str, set[str]]):
        self.scene_labels = scene_labels

    def score(self, unit: str, scene_id: str) -> float:
        return 1.0 if unit in self.scene_labels[scene_id] else 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator else 0.0


def unit_score_matrix(
    backbone: ProbeBackbone, units: Sequence[str], scene_ids: Sequence[str]
) -> np.ndarray:
    """返回 (len(units), len(scene_ids)) 的 cos 分数矩阵。"""
    unit_matrix = np.stack([backbone.unit_embedding(u) for u in units])
    scene_matrix = np.stack([backbone.scene_embedding(s) for s in scene_ids])
    unit_matrix = unit_matrix / np.maximum(np.linalg.norm(unit_matrix, axis=1, keepdims=True), 1e-8)
    scene_matrix = scene_matrix / np.maximum(np.linalg.norm(scene_matrix, axis=1, keepdims=True), 1e-8)
    return unit_matrix @ scene_matrix.T


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney U 形式的 AUROC，含并列值取平均秩。"""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    hits = labels[order]
    cumulative = np.cumsum(hits)
    precision = cumulative / (np.arange(len(hits)) + 1)
    return float((precision * hits).sum() / labels.sum())


def probe_a(
    backbone: ProbeBackbone,
    units: Sequence[str],
    scene_ids: Sequence[str],
    scene_labels: dict[str, set[str]],
    min_positives: int = 3,
    lexicon=None,
) -> tuple[list[dict], dict]:
    """Probe A：per-object presence AUROC/AP 与 macro 平均。

    ``lexicon`` 传入时应使用它的单复数等价类判断存在性；否则退化为精确匹配。
    2026-09-26 踩坑：早先版本一律精确匹配，把 `cabinet` 与 `cabinets`、
    `shoe` 与 `shoes` 当成不同对象，导致 15/304 个 unit 的正例被少算
    （`shoe` 从 17 掉到 3，直接因低于阈值被跳过）。
    """
    matrix = unit_score_matrix(backbone, units, scene_ids)
    rows: list[dict] = []
    for index, unit in enumerate(units):
        if lexicon is None:
            labels = np.array([unit in scene_labels[s] for s in scene_ids], dtype=bool)
        else:
            spellings = lexicon.spellings(unit)
            labels = np.array(
                [bool(spellings & scene_labels[s]) for s in scene_ids], dtype=bool
            )
        positives = int(labels.sum())
        if positives < min_positives or positives == len(scene_ids):
            rows.append(
                {
                    "unit": unit,
                    "positives": positives,
                    "auroc": "",
                    "average_precision": "",
                    "status": "skipped_low_variance",
                }
            )
            continue
        rows.append(
            {
                "unit": unit,
                "positives": positives,
                "auroc": round(auroc(matrix[index], labels), 4),
                "average_precision": round(average_precision(matrix[index], labels), 4),
                "status": "ok",
            }
        )
    scored = [r for r in rows if r["status"] == "ok"]
    macro = {
        "units_scored": len(scored),
        "units_skipped": len(rows) - len(scored),
        "macro_auroc": round(float(np.mean([r["auroc"] for r in scored])), 4) if scored else "",
        "macro_ap": round(float(np.mean([r["average_precision"] for r in scored])), 4) if scored else "",
        "median_auroc": round(float(np.median([r["auroc"] for r in scored])), 4) if scored else "",
    }
    return rows, macro


def probe_c(
    backbone: ProbeBackbone,
    queries: Sequence[dict],
    scene_ids: Sequence[str],
) -> dict:
    """Probe C：annotation-matched candidate set 内的联合 unit 排序正确率。"""
    index = {scene: i for i, scene in enumerate(scene_ids)}
    matrix = unit_score_matrix(backbone, sorted({u for q in queries for u in q["units"]}), scene_ids)
    unit_row = {u: r for r, u in enumerate(sorted({u for q in queries for u in q["units"]}))}

    comparisons = 0
    wins = 0
    per_query: list[dict] = []
    for query in queries:
        rows = [unit_row[u] for u in query["units"]]
        candidates = [s for s in query["candidates"] if s in index]
        if len(candidates) < 2:
            continue
        scores = {s: float(matrix[rows, index[s]].mean()) for s in candidates}
        gold = query["scene_id"]
        if gold not in scores:
            continue
        better = sum(1 for s in candidates if s != gold and scores[gold] > scores[s])
        total = len(candidates) - 1
        comparisons += total
        wins += better
        per_query.append(
            {
                "query_id": query["query_id"],
                "candidate_count": len(candidates),
                "pair_accuracy": better / total if total else "",
            }
        )
    return {
        "queries_used": len(per_query),
        "pair_comparisons": comparisons,
        "pair_accuracy": round(wins / comparisons, 4) if comparisons else "",
        "chance_level": 0.5,
        "per_query": per_query,
    }


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """含并列值平均秩的 Spearman 相关。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")

    def rank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(len(values), dtype=float)
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return ranks

    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denominator = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(rx @ ry / denominator) if denominator else float("nan")


def probe_b(
    stage_scores: Sequence[dict],
    visibility: dict[tuple[str, str], float],
) -> dict:
    """Probe B：partial visibility 响应（需部分场景 backbone 特征，待 B_full）。

    ``stage_scores`` 每项形如
    ``{"scene_id":..., "unit":..., "stage":..., "delta_score": float}``，
    ``visibility`` 给出 (scene_id, unit) -> r_o^(t)。
    """
    results: list[dict] = []
    for item in stage_scores:
        key = (item["scene_id"], item["unit"])
        if key not in visibility:
            continue
        results.append(
            {
                "scene_id": item["scene_id"],
                "unit": item["unit"],
                "delta_score": float(item["delta_score"]),
                "visibility": float(visibility[key]),
            }
        )
    if len(results) < 3:
        return {"status": "insufficient_data", "n": len(results)}
    rho = spearman(
        [r["visibility"] for r in results], [r["delta_score"] for r in results]
    )
    return {
        "status": "ok",
        "n": len(results),
        "spearman_rho": round(rho, 4),
        "note": "未做 cluster bootstrap；正式版需按 scene 聚类重采样",
    }
