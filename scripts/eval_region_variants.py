"""Batch-1 分析（1.1）评测端：算出 full / stage / contig / scat 的检索名次。

与 `build_retrieval_dump.py` 同口径（同一学生、同一冻结教师文本塔、同样的 rank 定义）。

三个工程要点（都是踩过坑之后加的）：
1. **每个 npz 只读一次**：区域对照的场景文件含 50 朵云，若按条件逐个读会解压 20 GB；
   这里先整场景缓存，再组装条件。
2. **固定编码器种子**：OpenShape 骨干的 FPS 采样是随机的，不固定则同一命令两次结果不同
   （实测 full R@1 在 10.07–11.20 间跳）。每个条件前重置种子，使条件间采样噪声**配对**。
3. **按条件落盘 + 断点续跑**：CPU 上整轮约 10–15 min，中途原生崩溃不至于全废；
   `--max-conditions` 控制单进程处理量。

用法：
  python scripts/eval_region_variants.py --student ... --repo-src src \
    --clouds data/interim/cloud_cache.npz --partial-dir data/processed/partial_clouds \
    --variants-dir data/processed/region_variants \
    --teacher-root data/processed/teacher_root_local --teacher-data data/scenedepict \
    --teacher-ckpt outputs/distill/ckpts/roma_sub444_clean_model_best.pth \
    --text-cache outputs/distill/_text_gallery_v3b.npy \
    --gallery configs/prototype_scenes.txt --draws 5 --tag v3b \
    --out outputs/distill/dump_region_variants_v3b.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")      # CPU 前向必须单线程，否则不可复现
import torch                                        # noqa: E402

torch.set_num_threads(1)

CAPTIONS_PER_SCENE = 10
STAGE_TAGS = ("20", "40", "60", "80", "final")


def read_list(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--partial-dir", required=True)
    ap.add_argument("--variants-dir", required=True)
    ap.add_argument("--variants-packed", default=None,
                    help="pack_region_variants.py 产出的大数组（mmap 按条件切片，省内存）")
    ap.add_argument("--mesh-depth-dir", default=None,
                    help="make_mesh_depth_clouds.py 产出目录；给了就额外评测 mdepth<stage> 条件")
    ap.add_argument("--clean-dir", default=None,
                    help="rand_region 目录（含 clean<stage>_xyz）；给了就额外评测 clean<stage> 条件")
    ap.add_argument("--common-dir", default=None,
                    help="共同有效射线对照目录（make_mesh_depth_common_rays.py 产出，"
                         "含 scommon<stage>_xyz 与 mcommon<stage>_xyz）；给了就额外评测这两个条件")
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--text-cache", default=None)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--tag", default="v3b")
    ap.add_argument("--encoder-seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts-dir", default=None)
    ap.add_argument("--max-conditions", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0, help="分片编号（多进程并行用）")
    ap.add_argument("--nshards", type=int, default=1, help="分片总数")
    ap.add_argument("--only", default=None,
                    help="只算这些条件（逗号分隔，例如 full,stage20,stage40）；"
                         "用于在已有 parts 之外补算少量条件")
    ap.add_argument("--with-pred", action="store_true",
                    help="额外保存逐 query 的 top-1 gallery 下标 pred_<cond>"
                         "（taxonomy 的 L2 需要它）")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student, text_embeddings

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    clouds = {k: v for k, v in np.load(args.clouds, allow_pickle=True).items()}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)
    caps = None
    if args.text_cache and Path(args.text_cache).exists():
        text = np.load(args.text_cache)
        print(f"复用文本嵌入缓存 {args.text_cache} {text.shape}", flush=True)
    else:
        caps_by_scene: dict[str, list[str]] = {}
        for split in ("train", "val"):
            data = json.loads((Path(args.teacher_data) /
                               f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
            for i in range(0, len(data), CAPTIONS_PER_SCENE):
                caps_by_scene[data[i]["scene_id"]] = [d["description"]
                                                      for d in data[i:i + CAPTIONS_PER_SCENE]]
        caps = [c for s in gallery for c in caps_by_scene[s]]

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    model = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, True)
    model.load_state_dict(ck["model"])
    model.eval()
    if caps is not None:
        text = text_embeddings(Path(args.teacher_root), Path(args.teacher_ckpt), caps, device)
        if args.text_cache:
            np.save(args.text_cache, text)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    print("模型与文本塔载入完成", flush=True)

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

    # ---- 条件计划：**按需加载**（内存受限：本机可用 ~3 GB，不能把所有点云同时放内存）----
    packed = None
    key_index: dict[str, int] = {}
    if args.variants_packed and Path(args.variants_packed).exists():
        packed = np.load(args.variants_packed, mmap_mode="r")
        key_index = {k: i for i, k in enumerate(json.loads(
            Path(args.variants_packed).with_suffix(".keys.json")
            .read_text(encoding="utf-8"))["keys"])}
        print(f"使用打包数组 {packed.shape}（mmap，按条件切片）", flush=True)

    def load_variant(key: str):
        if packed is not None:
            ki = key_index[key]
            sel = [gi for gi in range(n) if packed[gi, ki].any()]
            return [np.asarray(packed[gi, ki]) for gi in sel], sel
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.variants_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if f"{key}_xyz" in z:
                items.append(np.concatenate([z[f"{key}_xyz"], z[f"{key}_rgb"]], -1))
                sel.append(gi)
        return items, sel

    def load_stage(xk: str):
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.partial_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if xk in z:
                items.append(np.concatenate([z[xk], z[xk.replace("_xyz", "_rgb")]], -1))
                sel.append(gi)
        return items, sel

    def load_mesh_depth(tag: str):
        xk = f"mdepth{tag}_xyz"
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.mesh_depth_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if xk in z:
                items.append(np.concatenate([z[xk], z[f"mdepth{tag}_rgb"]], -1))
                sel.append(gi)
        return items, sel

    def load_clean(tag: str):
        xk = f"clean{tag}_xyz"
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.clean_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if xk in z:
                items.append(np.concatenate([z[xk], z[f"clean{tag}_rgb"]], -1))
                sel.append(gi)
        return items, sel

    def load_common(prefix: str, tag: str):
        """共同有效射线对照（R2）：同一批像素上的真实深度 / 网格深度。"""
        xk = f"{prefix}{tag}_xyz"
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.common_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if xk in z:
                items.append(np.concatenate([z[xk], z[f"{prefix}{tag}_rgb"]], -1))
                sel.append(gi)
        return items, sel

    plan: list[tuple[str, object]] = [
        ("full", lambda: ([np.concatenate([clouds[f"{row_of[s][0]}_xyz"][row_of[s][1], 0],
                                           clouds[f"{row_of[s][0]}_rgb"][row_of[s][1], 0]], -1)
                           for s in gallery], list(range(n))))]
    for tag in STAGE_TAGS:
        xk = f"stage{tag}_xyz" if tag != "final" else "final_xyz"
        plan.append((f"stage{tag}", (lambda xk=xk: load_stage(xk))))
    for r in range(1, args.draws + 1):
        for kind in ("contig", "scat"):
            for tag in STAGE_TAGS:
                key = f"{kind}{r}_{tag}"
                plan.append((key, (lambda key=key: load_variant(key))))
    if args.mesh_depth_dir:
        for tag in STAGE_TAGS:
            plan.append((f"mdepth{tag}", (lambda tag=tag: load_mesh_depth(tag))))
    if args.clean_dir:
        for tag in STAGE_TAGS:
            plan.append((f"clean{tag}", (lambda tag=tag: load_clean(tag))))
    if args.common_dir:
        for tag in STAGE_TAGS:
            for prefix in ("scommon", "mcommon"):
                plan.append((f"{prefix}{tag}",
                             (lambda p=prefix, t=tag: load_common(p, t))))

    parts = Path(args.parts_dir) if args.parts_dir else \
        Path(args.out).parent / "region_var_parts" / args.tag
    parts.mkdir(parents=True, exist_ok=True)
    todo = [(nm, fn) for nm, fn in plan if not (parts / f"{nm}.npz").exists()]
    if args.only:
        want = [w.strip() for w in args.only.split(",") if w.strip()]
        known = {nm for nm, _ in plan}
        missing = [w for w in want if w not in known]
        if missing:
            raise SystemExit(f"--only 里有未知条件：{missing}")
        todo = [(nm, fn) for nm, fn in plan if nm in want]
    if args.nshards > 1:
        todo = [x for i, x in enumerate(todo) if i % args.nshards == args.shard]
    print(f"条件总数 {len(plan)}，待算 {len(todo)}", flush=True)
    for name, loader in todo[: args.max_conditions]:
        items, sel = loader()
        torch.manual_seed(args.encoder_seed)      # 条件间采样噪声配对
        z = encode(items)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        cols = np.array([gi * CAPTIONS_PER_SCENE + q for gi in sel
                         for q in range(CAPTIONS_PER_SCENE)])
        sims = z @ text[cols].T
        ranks = np.full(n * CAPTIONS_PER_SCENE, 10 ** 6, np.int64)
        top1 = np.zeros(n * CAPTIONS_PER_SCENE, np.float32)
        for li, gi in enumerate(sel):
            for q in range(CAPTIONS_PER_SCENE):
                ci = li * CAPTIONS_PER_SCENE + q
                col = sims[:, ci]
                order = np.argsort(-col, kind="stable")
                target = int(np.where(order == li)[0][0])
                gci = gi * CAPTIONS_PER_SCENE + q
                ranks[gci] = target
                top1[gci] = float(col[order[0]])
        keep = np.sort(np.array([gi * CAPTIONS_PER_SCENE + q for gi in sel
                                 for q in range(CAPTIONS_PER_SCENE)]))
        extra = {}
        if args.with_pred:
            # 逐 query 的 top-1 gallery 下标（sel 里的行号 → 全局 gallery 下标）
            pred = np.zeros(n * CAPTIONS_PER_SCENE, np.int32)
            for li, gi in enumerate(sel):
                for q in range(CAPTIONS_PER_SCENE):
                    ci = li * CAPTIONS_PER_SCENE + q
                    gci = gi * CAPTIONS_PER_SCENE + q
                    pred[gci] = sel[int(np.argmax(sims[:, ci]))]
            extra["pred"] = pred[keep]
        np.savez_compressed(parts / f"{name}.npz", ranks=ranks[keep], queries=keep,
                            top1=top1[keep], n_gallery=np.int32(len(sel)), **extra)
        print(f"  {name:14s} gallery={len(sel):3d} "
              f"R@1={100 * float((ranks[keep] < 1).mean()):.2f}", flush=True)
        del items

    done = {p.stem for p in parts.glob("*.npz")}
    # --only 时只汇总被点名的条件（否则会等齐 66 个条件才落盘）
    names_all = [nm for nm, _ in plan if not args.only or nm in want]
    if set(names_all) <= done:
        payload: dict[str, np.ndarray] = {"gallery_scenes": np.array(gallery, dtype=object)}
        summary = {}
        for nm in names_all:
            p = np.load(parts / f"{nm}.npz")
            payload[f"ranks_{nm}"] = p["ranks"]
            payload[f"queries_{nm}"] = p["queries"]
            payload[f"top1_{nm}"] = p["top1"]
            if "pred" in p:
                payload[f"pred_{nm}"] = p["pred"]
            summary[nm] = {"n_gallery": int(p["n_gallery"]), "n_query": int(p["queries"].size),
                           "R@1": 100 * float((p["ranks"] < 1).mean()),
                           "R@5": 100 * float((p["ranks"] < 5).mean())}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **payload)
        (out.with_suffix(".json")).write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"全部条件就绪 → {out}")
    else:
        missing = [nm for nm in names_all if nm not in done]
        print(f"仍缺 {len(missing)} 个条件（例：{missing[:4]}）；重跑本命令即可续算")


if __name__ == "__main__":
    main()
