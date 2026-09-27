"""用训练好的 RoMa（Bi-GRU）在**指定 gallery** 上做 gallery-relative 检索评测。

为什么需要它
------------
官方 `train.py` 的 `validate()` 只会评测固定的 val 划分（141 场景），无法回答
这一类问题：「把检索范围换成 150 场景 benchmark gallery（120 train + 30 val）后，
数字会变成多少？其中被训练见过的场景贡献了多少？」

本脚本把评测拆开：给定 gallery 名单 → 取这些场景的 grid 特征/pos/10 条描述 →
用 checkpoint 编码 → 在 gallery 内部算 rank → 同时输出
  ① 全 gallery 指标（官方 i2t/t2i 口径）
  ② 按 split（seen=train / unseen=val）分组的指标
  ③ 对 unseen 子集额外算「只在子集内检索」的指标（用来分离"更多干扰项"与"记忆"）

用法（在 RoMa_port 的 run_root 下执行，与训练同一份数据布局）：
    python scripts/eval_roma_gallery.py \
        --run-root /root/roma_run --ckpt /root/roma_run/runs/roma_bigru_ourdata/model_best.pth \
        --gallery val141 --out /root/roma_run/eval_val141.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAPTIONS_PER_SCENE = 10


def load_block_scenes(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    scenes = []
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        block = data[i:i + CAPTIONS_PER_SCENE]
        ids = {d["scene_id"] for d in block}
        assert len(ids) == 1, f"{path}: 第 {i // CAPTIONS_PER_SCENE} 块 scene_id 不唯一"
        scenes.append(block[0]["scene_id"])
    return scenes


def build_gallery(name: str, data_dir: Path, proto_file: Path) -> list[tuple[str, str]]:
    """返回 [(scene_id, split)]，顺序即 gallery 顺序。"""
    if name == "val141":
        return [(s, "val") for s in load_block_scenes(data_dir / "3D_Text_Retrv_val_final_sorted.json")]
    if name == "proto150":
        rows = []
        for line in proto_file.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            rows.append((parts[0], parts[1]))
        return rows
    raise SystemExit(f"未知 gallery: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, help="含 data/ 与 BiGRU/ 的目录")
    ap.add_argument("--data-root", default=None,
                    help="特征所在目录（默认 <run-root>/data）。用子集训练出来的模型评测"
                         "完整 gallery 时，训练目录里没有 gallery 场景，需要指向全量数据目录")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gallery", default="val141", choices=["val141", "proto150"])
    ap.add_argument("--proto-file", default=None, help="proto150 用的名单，默认 <repo>/configs/prototype_scenes.txt")
    ap.add_argument("--batch-scenes", type=int, default=30)
    ap.add_argument("--batch-caps", type=int, default=25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="结果 json 输出路径")
    ap.add_argument("--report-proto-subset", action="store_true",
                    help="额外报告「本 gallery 中同时属于 150-scene 名单」的那部分 query 的指标"
                         "（rank 仍在整个 gallery 内计算），用于把"
                         "「这些场景本身难」与「被记忆场景挤下去」分开")
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    data_dir = Path(args.data_root).resolve() if args.data_root else run_root / "data"
    bigru = run_root / "BiGRU"
    sys.path.insert(0, str(bigru))

    from lib.vocab import deserialize_vocab                      # noqa: E402
    from lib.datasets.image_caption import process_caption        # noqa: E402
    from lib.vse import VSEModel                                  # noqa: E402

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    proto_file = Path(args.proto_file) if args.proto_file else (
        Path(__file__).resolve().parents[1] / "configs" / "prototype_scenes.txt")
    gallery = build_gallery(args.gallery, data_dir, proto_file)
    n_g = len(gallery)
    print(f"gallery={args.gallery} 规模={n_g}", flush=True)

    # ---- 词表与模型 ----
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    opt = ckpt["opt"]
    vocab = deserialize_vocab(str(run_root / "vocab" / "my_data_vocab.json"))
    vocab.add_word("<mask>")          # 与 train.py 完全一致
    opt.vocab_size = len(vocab)
    model = VSEModel(opt)
    model.load_state_dict(ckpt["model"])
    model.val_start()
    for m in (model.img_enc, model.txt_enc):
        m.to(device)
    print(f"checkpoint epoch={ckpt.get('epoch')} best_rsum={ckpt.get('best_rsum')}", flush=True)

    # ---- 取 gallery 场景的特征与描述 ----
    arrays, texts = {}, {}
    for split in ("train", "val"):
        arrays[split] = {
            "grid": np.load(data_dir / f"3D_Text_Retrv_grid_{split}.npy", mmap_mode="r"),
            "pos": np.load(data_dir / f"3D_Text_Retrv_pos_{split}.npy", mmap_mode="r"),
            "scenes": load_block_scenes(data_dir / f"3D_Text_Retrv_{split}_final_sorted.json"),
            "caps": json.loads((data_dir / f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8")),
        }

    grid = np.zeros((n_g, arrays["train"]["grid"].shape[1], arrays["train"]["grid"].shape[2]), np.float32)
    pos = np.zeros((n_g, 200, 3), np.float32)
    captions: list[str] = []
    for gi, (scene, split) in enumerate(gallery):
        a = arrays[split]
        try:
            row = a["scenes"].index(scene)
        except ValueError:
            raise SystemExit(f"{scene} 不在 {split} 划分里")
        grid[gi] = np.asarray(a["grid"][row], np.float32)
        pos[gi] = np.asarray(a["pos"][row], np.float32)
        captions.extend(a["caps"][row * CAPTIONS_PER_SCENE:(row + 1) * CAPTIONS_PER_SCENE][_i]["description"]
                        for _i in range(CAPTIONS_PER_SCENE))

    # 官方 dataloader 的逐场景 min-max 归一化（只作用于 x、y）
    for d in range(2):
        lo = pos[:, :, d].min(axis=1, keepdims=True)
        hi = pos[:, :, d].max(axis=1, keepdims=True)
        pos[:, :, d] = (pos[:, :, d] - lo) / np.maximum(hi - lo, 1e-12)

    # ---- 编码场景侧 ----
    img_embs = np.zeros((n_g, grid.shape[2]), np.float32)
    with torch.no_grad():
        for s in range(0, n_g, args.batch_scenes):
            e = min(s + args.batch_scenes, n_g)
            g = torch.as_tensor(grid[s:e], device=device)
            p = torch.as_tensor(pos[s:e], device=device)
            lens = torch.full((e - s,), grid.shape[1], dtype=torch.float32, device=device)
            emb1, emb2 = model.img_enc(g, lens, p)
            img_embs[s:e] = emb2.cpu().numpy()
            print(f"  scene {e}/{n_g}", flush=True)

    # ---- 编码文本侧 ----
    cap_embs = np.zeros((len(captions), grid.shape[2]), np.float32)
    with torch.no_grad():
        for s in range(0, len(captions), args.batch_caps):
            e = min(s + args.batch_caps, len(captions))
            toks = [process_caption(vocab, c) for c in captions[s:e]]
            lengths = torch.tensor([len(t) for t in toks], dtype=torch.float32, device=device)
            padded = torch.zeros(e - s, 500, dtype=torch.long)
            for i, t in enumerate(toks):
                padded[i, :len(t)] = t
            _, emb2 = model.txt_enc(padded.to(device), lengths, None)
            cap_embs[s:e] = emb2.cpu().numpy()
            print(f"  caption {e}/{len(captions)}", flush=True)

    # ---- 相似度与 rank（rank 在**整个 gallery** 内计算，模拟部署条件）----
    sims = img_embs @ cap_embs.T                       # (n_scenes, 10*n_scenes)

    # T2P：每条描述作为一个 query
    t2p_rank = np.zeros(len(captions))
    for j in range(len(captions)):
        order = np.argsort(-sims[:, j], kind="stable")
        rank = int(np.where(order == j // CAPTIONS_PER_SCENE)[0][0])
        t2p_rank[j] = rank

    # P2T：每个场景取它 10 条描述里最好的名次
    p2t_rank = np.zeros(n_g)
    for i in range(n_g):
        cols = np.arange(i * CAPTIONS_PER_SCENE, (i + 1) * CAPTIONS_PER_SCENE)
        ranks = []
        for c in cols:
            order = np.argsort(-sims[i], kind="stable")
            ranks.append(int(np.where(order == c)[0][0]))
        p2t_rank[i] = min(ranks)

    # 子集内检索（unseen 场景只在 unseen 内部排名的版本）
    def subset_inner(sel_idx):
        sub_sims = sims[np.ix_(sel_idx, [j for i in sel_idx for j in range(i * 10, i * 10 + 10)])]
        ranks = []
        for local_i, _gi in enumerate(sel_idx):
            for local_j in range(10):
                order = np.argsort(-sub_sims[:, local_i * 10 + local_j], kind="stable")
                ranks.append(int(np.where(order == local_i)[0][0]))
        return np.array(ranks)

    def rk(ranks, k):
        return 100.0 * float((ranks < k).mean())

    splits = np.array([s for _, s in gallery])
    res = {"gallery": args.gallery, "n_scenes": n_g, "n_queries": len(captions),
           "ckpt": str(args.ckpt), "epoch": int(ckpt.get("epoch", -1))}
    for tag, sel in (("all", np.arange(n_g)),
                     ("seen_train", np.where(splits == "train")[0]),
                     ("unseen_val", np.where(splits == "val")[0])):
        if len(sel) == 0:
            continue
        tr = t2p_rank[np.concatenate([np.arange(i * 10, i * 10 + 10) for i in sel])]
        pr = p2t_rank[sel]
        res[tag] = {"n_scenes": int(len(sel)),
                    "t2p_R1": rk(tr, 1), "t2p_R5": rk(tr, 5), "t2p_R10": rk(tr, 10), "t2p_R30": rk(tr, 30),
                    "p2t_R1": rk(pr, 1), "p2t_R5": rk(pr, 5), "p2t_R10": rk(pr, 10), "p2t_R30": rk(pr, 30),
                    "t2p_median_rank": float(np.median(tr)) + 1}
        if tag != "all":
            inner = subset_inner(sel)
            res[tag]["subset_only_t2p_R1"] = rk(inner, 1)
            res[tag]["subset_only_t2p_R5"] = rk(inner, 5)

    for tag in ("all", "seen_train", "unseen_val"):
        if tag in res:
            r = res[tag]
            extra = ""
            if "subset_only_t2p_R1" in r:
                extra = f"  | 若只在同子集内检索: R@1 {r['subset_only_t2p_R1']:.1f} R@5 {r['subset_only_t2p_R5']:.1f}"
            print(f"{tag:12s} n={r['n_scenes']:3d}  T2P R@1/R@5/R@10 = "
                  f"{r['t2p_R1']:.1f}/{r['t2p_R5']:.1f}/{r['t2p_R10']:.1f}"
                  f"  | P2T R@1/R@5/R@10 = {r['p2t_R1']:.1f}/{r['p2t_R5']:.1f}/{r['p2t_R10']:.1f}{extra}")

    if args.report_proto_subset:
        proto_scenes = {s for s, _ in build_gallery("proto150", data_dir, proto_file)}
        sel = np.array([i for i, (s, _) in enumerate(gallery) if s in proto_scenes])
        if len(sel):
            tr = t2p_rank[np.concatenate([np.arange(i * 10, i * 10 + 10) for i in sel])]
            pr = p2t_rank[sel]
            res["proto_subset_in_gallery"] = {
                "n_scenes": int(len(sel)), "t2p_R1": rk(tr, 1), "t2p_R5": rk(tr, 5),
                "t2p_R10": rk(tr, 10), "p2t_R1": rk(pr, 1), "p2t_R5": rk(pr, 5),
                "p2t_R10": rk(pr, 10)}
            r = res["proto_subset_in_gallery"]
            print(f"{'proto子集':12s} n={r['n_scenes']:3d}  T2P R@1/R@5/R@10 = "
                  f"{r['t2p_R1']:.1f}/{r['t2p_R5']:.1f}/{r['t2p_R10']:.1f}"
                  f"  | P2T R@1/R@5/R@10 = {r['p2t_R1']:.1f}/{r['p2t_R5']:.1f}/{r['p2t_R10']:.1f}"
                  f"   （rank 仍在全 {n_g} 场景内计算）")

    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
