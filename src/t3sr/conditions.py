"""条件名解析：让所有分析脚本读同一个「统一评测 dump」。

统一 dump（`outputs/distill/dump_unified_*.npz`，每模型固定编码器种子跑一次）里：

* 轨迹条件叫 ``stage20`` … ``stagefinal``（旧 dump 里最后一段叫 ``final``）；
* 同覆盖率**连续**区域叫 ``contig1_20`` … ``contig5_final``（每场景 5 抽）；
* 同覆盖率**散点**对照叫 ``scat1_20`` … ``scat5_final``（每场景 5 抽，旧 dump 里叫 ``rand20``）；
* 同区域干净点 ``clean20`` … ``cleanfinal``；同位姿换深度 ``mdepth20`` … ``mdepthfinal``。

多抽次条件不能按名次平均，所以这里统一用**逐 query 的 R@1 命中率**（0–1）表示一个
条件：单条件即 0/1，5 抽次取均值就是该 query 在该条件下的期望命中率，
于是 ``R@1 = hits.mean()``，而抽样波动被抽次平均吸收。置信度（``top1``）同样取抽次均值。
"""

from __future__ import annotations

import numpy as np

CAPTIONS_PER_SCENE = 10
STAGE_TAGS = ("20", "40", "60", "80", "final")
DRAWS = 5


def stage_key(d, st: str) -> str:
    """轨迹条件的键名：统一 dump 用 ``stagefinal``，旧 dump 用 ``final``。"""
    return f"stage{st}" if f"ranks_stage{st}" in d else st


def draw_keys(d, kind: str, st: str, draws: int = DRAWS) -> list[str]:
    """``scat``/``contig`` 的抽次键名；旧 dump 的 ``rand<st>`` 作为兼容回退。"""
    keys = [k for k in (f"{kind}{r}_{st}" for r in range(1, draws + 1))
            if f"ranks_{k}" in d]
    if keys:
        return keys
    legacy = f"rand{st}"
    return [legacy] if kind == "scat" and f"ranks_{legacy}" in d else []


def _take(key: str, qids: np.ndarray, d) -> np.ndarray:
    """把某条件的数组按 qids 的顺序对齐（条件之间 query 顺序可能不同）。"""
    q = np.asarray(d[f"queries_{key}"], dtype=int)
    if np.array_equal(q, qids):
        return slice(None)
    pos = {int(x): i for i, x in enumerate(q)}
    return [pos[int(x)] for x in qids]


def hits(d, cond, qids: np.ndarray | None = None) -> np.ndarray:
    """逐 query 的 R@1 命中率（多抽次取均值），对齐到 qids 顺序。"""
    keys = [cond] if isinstance(cond, str) else list(cond)
    if qids is None:
        qids = np.asarray(d[f"queries_{keys[0]}"], dtype=int)
    qids = np.asarray(qids, dtype=int)
    acc = np.zeros(len(qids))
    for k in keys:
        r = np.asarray(d[f"ranks_{k}"], dtype=float)[_take(k, qids, d)]
        acc += (r < 1)
    return acc / len(keys)


def confs(d, cond, qids: np.ndarray | None = None) -> np.ndarray:
    """逐 query 的 top-1 相似度（多抽次取均值），对齐到 qids 顺序。"""
    keys = [cond] if isinstance(cond, str) else list(cond)
    if qids is None:
        qids = np.asarray(d[f"queries_{keys[0]}"], dtype=int)
    qids = np.asarray(qids, dtype=int)
    acc = np.zeros(len(qids))
    for k in keys:
        acc += np.asarray(d[f"top1_{k}"], dtype=float)[_take(k, qids, d)]
    return acc / len(keys)


def preds(d, cond, qids: np.ndarray | None = None) -> np.ndarray:
    """逐 query 的 top-1 gallery 下标（需要 ``pred_<cond>`` 字段；只支持单条件）。"""
    if not isinstance(cond, str):
        raise TypeError("preds 只支持单条件（名次不能对抽次取均值）")
    if qids is None:
        qids = np.asarray(d[f"queries_{cond}"], dtype=int)
    qids = np.asarray(qids, dtype=int)
    return np.asarray(d[f"pred_{cond}"], dtype=int)[_take(cond, qids, d)]
