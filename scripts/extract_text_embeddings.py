"""用本地 CLIP ViT-B/32 文本塔抽取 prompt / 描述特征，供 unit probe 使用。

必须在带 torch + transformers 的环境里运行（本工程是 D:\\25328\\conda-envs\\dl）：

    D:\\25328\\conda-envs\\dl\\python.exe scripts/extract_text_embeddings.py

产出 data/interim/clip_text_embeddings.npz：
    scene_ids            (N,)     gallery 场景 id
    scene_embeddings     (N,512)  该场景 10 条 SceneDepict 描述的平均文本特征
    units                (U,)     可映射的 object unit
    prompt_names         (P,)     固定模板名（T1..T4）
    unit_embeddings      (P,U,512) 每个模板下每个 unit 的文本特征
    description_embeddings (N,10,512) 逐条描述特征（便于后续换池化方式）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import Lexicon, load_ontology, load_scene_labels  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


CLIP_DIR = ROOT / "data" / "weights" / "clip-vit-base-patch32"
LABEL_TSV = ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv"
SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"
DESCRIPTIONS = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_train_final_sorted.json",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_val_final_sorted.json",
}
OUT = ROOT / "data" / "interim" / "clip_text_embeddings.npz"

# 计划里固定的四个模板（第 2–3 周用 B_zero 预跑，第 4 周用 B_full 正式定）
PROMPTS = {
    "T1": "{object}",
    "T2": "a {object}",
    "T3": "a room containing a {object}",
    "T4": "there is a {object} in the room",
}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unprojected",
        action="store_true",
        help="用 CLIPTextModel 的 pooler_output（未过 text_projection），仅用于复现早期错误结果",
    )
    args = parser.parse_args()

    from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer

    print(f"加载 CLIP 文本塔：{CLIP_DIR}")
    tokenizer = CLIPTokenizer.from_pretrained(str(CLIP_DIR))
    if args.unprojected:
        # 注意：CLIP 的文本嵌入是 text_projection(pooler_output)，而
        # CLIPTextModel 不含 text_projection。用它抽出来的是**未投影**特征，
        # 与任何在 CLIP 联合空间里对齐的模型（如 OpenShape B_zero）都无法比较。
        # 2026-09-26 因此误判过"B_zero 的文本对齐坏了"，保留该分支用于复现。
        print("警告：使用未投影的 pooler_output（仅用于复现早期错误结果）")
        text_model = CLIPTextModel.from_pretrained(str(CLIP_DIR))
        text_model.eval()
    else:
        full_model = CLIPModel.from_pretrained(str(CLIP_DIR))
        full_model.eval()

    def embed(texts: list[str], batch: int = 64) -> np.ndarray:
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), batch):
                chunk = texts[start : start + batch]
                tokens = tokenizer(
                    chunk, padding=True, truncation=True, max_length=77, return_tensors="pt"
                )
                out = (
                    text_model(**tokens).pooler_output
                    if args.unprojected
                    # 显式走 text_model + text_projection，语义明确：
                    # CLIP 的文本嵌入 = text_projection(pooler_output)
                    else full_model.text_projection(
                        full_model.text_model(**tokens).pooler_output
                    )
                )
                out = out / out.norm(dim=-1, keepdim=True)
                vectors.append(out.cpu().numpy())
        return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 512), np.float32)

    gallery = [
        line.split()[0]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    split_of = {
        line.split()[0]: line.split()[1]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    print(f"gallery {len(gallery)} 个场景")

    # ---- object unit 词表：来自外部本体表，与 query_audit 保持同一词典 ----
    ontology = load_ontology(LABEL_TSV)
    lexicon = Lexicon.build(ontology)
    scene_labels = load_scene_labels(SCAN_ROOT, gallery)
    present = {lexicon.rep_of.get(label, label) for labels in scene_labels.values() for label in labels}
    units = sorted(u for u in present if not u.startswith("__"))
    units = [u for u in units if u not in lexicon.dropped_homographs]
    print(f"object unit {len(units)} 个")

    prompt_names = list(PROMPTS)
    unit_embeddings = np.zeros((len(prompt_names), len(units), 512), dtype=np.float32)
    for index, name in enumerate(prompt_names):
        texts = [PROMPTS[name].format(object=unit) for unit in units]
        unit_embeddings[index] = embed(texts)
        print(f"  模板 {name} 完成（示例：{texts[0]!r}）")

    # ---- 场景描述特征 ----
    descriptions: dict[str, list[str]] = {}
    for split, path in DESCRIPTIONS.items():
        for item in json.loads(path.read_text(encoding="utf-8")):
            if split_of.get(item["scene_id"]) == split:
                descriptions.setdefault(item["scene_id"], []).append(item["description"])
    widths = {len(v) for v in descriptions.values()}
    print(f"场景描述：{len(descriptions)} 个场景，每场景条数 {sorted(widths)}")

    max_n = max(len(v) for v in descriptions.values())
    description_embeddings = np.zeros((len(gallery), max_n, 512), dtype=np.float32)
    scene_embeddings = np.zeros((len(gallery), 512), dtype=np.float32)
    for index, scene in enumerate(gallery):
        texts = descriptions.get(scene, [""])
        vectors = embed(texts)
        description_embeddings[index, : vectors.shape[0]] = vectors
        mean = vectors.mean(axis=0)
        scene_embeddings[index] = mean / (np.linalg.norm(mean) + 1e-8)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        scene_ids=np.array(gallery),
        scene_embeddings=scene_embeddings,
        description_embeddings=description_embeddings,
        units=np.array(units),
        prompt_names=np.array(prompt_names),
        unit_embeddings=unit_embeddings,
    )
    print(f"已写入 {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
