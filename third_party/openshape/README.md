# Vendored OpenShape PointBERT (B_zero)

来源：<https://github.com/Colin97/OpenShape_code>（`src/models/ppat.py` 与
`src/models/pointnet_util.py`），用于加载官方发布的
`OpenShape/openshape-pointbert-vitb32-rgb` checkpooint。

为什么直接 vendored 而不是当依赖：

1. 该仓库的 `models/__init__.py` 会 import `Minkowski`（需要 MinkowskiEngine，
   Windows 上无法安装），我们只需要 `ppat.py`；
2. `pointnet_util.py` 里 `farthest_point_sample` 依赖 `dgl.geometry`，但作者
   在同一函数里保留了纯 PyTorch 的等价实现（dgl 调用下方的死代码），
   本项目改用那份纯 torch 版本，从而去掉 DGL 依赖。

**重要更正**：OpenShape 并没有单独叫 `pointbert.py` 的文件，它的 PointBERT
实现就放在 `ppat.py` 里——`models/__init__.py` 中
`config.model.name == "PointBERT"` 映射到 `ppat.make(config)`。
checkpoint 的 key（`pc_encoder.sa.*` / `lift` / `cls_token` / `transformer.layers`）
与 `ppat.PointPatchTransformer` 的属性名逐一对得上，对应 `scaling=3`、`in_dim=6`。

除 dgl 替换外未做任何改动。
