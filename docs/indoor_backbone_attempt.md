# 路径 2 实测报告：室内预训练点云骨干（2026-09-27）

## 背景与目标

上一轮发现：OpenShape PointBERT 在 **Objaverse 物体级**数据上预训练，用在
**室内场景级**点云上是强 OOD，full-scene val R@1 只有 0.0993，**低于一个只训
文本 MLP 的便宜参照（0.116）**。

因此本轮换用**在室内场景数据上预训练**的骨干，看能否把 Backbone Gate 的
full-scene R@1 推上去。

## 1. 可行性结论：环境侧全部打通

| 项 | 结论 |
| --- | --- |
| CUDA 编译 | **可行**。`nvcc` 在 `/usr/local/cuda-12.8/bin/`（不在 PATH），gcc 11。成功编译 openpoints 的 `pointnet2_batch` 与 `pointops` |
| PyG 依赖 | `torch_cluster 1.6.3+pt28cu128`、`torch_scatter 2.1.2+pt28cu128` 有 **cp312 预编译轮子**，直接装 |
| 模型库 | HuggingFace 组织 **`torch-pointcloud` 有 159 个注册模型**，室内权重齐全；`pip install torch-pointcloud` 即可用 |
| 权重下载 | 官方 `huggingface.co` 在实例上**不可达**，但 **`hf-mirror.com` 可用**；需手工下载放到 `~/.cache/torch-pointcloud/models/<name>/model.safetensors` |

### 可用的室内预训练模型（部分）

| 名称 | 数据 | 备注 |
| --- | --- | --- |
| `pointnext-base.s3dis-area5.openpoints` | S3DIS Area5 | mIoU 67.5，3.84M 参数 |
| `pointnext-lg.s3dis-area1..6.openpoints` | S3DIS | 更大版本 |
| `point-transformer.scannet20` | ScanNet20 | 直接用 ScanNet 权重 |
| `dgcnn.scannet20.an-tao` | ScanNet20 | 更轻 |
| `octformer-base.scannet20.octree-nn` | ScanNet20 | 需 spconv |
| `concerto-{tiny,small,base,large}.pretrain.pointcept` | 自监督 | CONCERTO，需 spconv |
| `concerto-large-lp.scannet20.pointcept` | ScanNet20 | **自监督 + ScanNet20，理论最合适**，需 spconv |
| `3detr.scannet.fair` / `3detr.sunrgbd.fair` | 检测 | 任务不符 |

## 2. 实测：S3DIS PointNeXt

用 `pointnext-base.s3dis-area5.openpoints` 编码 705 个场景（输入 8192 点，xyz+rgb，
`forward_features` 返回最粗层 token，均值池化成 512 维），再用同一套对比学习
流程训练文本投影：

| 场景侧表示 | val R@1 | val R@5 | 相对随机 | train R@1 |
| --- | ---: | ---: | ---: | ---: |
| B_full（Objaverse PointBERT，Unfrozen） | 0.0993 | 0.260 | 14× | 0.591 |
| grid 特征 + 文本 MLP（参照，最优） | **0.116** | 0.372 | 16× | 0.237 |
| **PointNeXt S3DIS（本轮）** | **0.0511** | 0.179 | 7× | 0.679 |

随机水平 = 1/141 = 0.0071。

**室内分割骨干反而更差。**

## 3. 为什么可能不行（含未排除的自身原因）

### 3.1 可能的主因：任务不匹配

语义分割特征编码的是**逐点语义**（墙 / 地板 / 椅子 / 桌子）。把它均值池化成场景级
描述子，近似于一个"语义构成直方图"。而**同类房间的语义构成高度相似**——
两个会议室都有桌、椅、墙、地板——因此这种描述子的**场景级判别力天然弱**。

这与我们此前发现的 `D_pct` 现象是同一件事的两面：室内场景的标注级候选集本来就
不容易区分。

### 3.2 未排除的自身实现原因（不能据此完全否定路径 2）

1. **只池化了最粗层。** 8192 点经过 4 次降采样后最粗层只剩约 32 个 token，
   可能丢掉了判别性细节。更合理的是拼接多尺度输出或做注意力池化。
2. **`norm_pos` 语义可能不对。** S3DIS 训练时该字段是**房间归一化坐标**，
   我直接传了单位球坐标。输入语义对不上会直接劣化特征。
3. **`x` 的 4 个通道**：模型期望 4 通道（xyz + 1），我没有核对第 4 通道的具体含义。

**结论：本轮结果偏低可能有一部分是我的预处理与池化造成的，需要再做一版才能定论。**

## 4. 下一步的方法清单（按推荐排序）

### 路径 3：知识蒸馏 ← 我认为最该做

教师 = **已经在 SceneDepict 上训过的 grid 特征**（我们手上最好的表示，0.116，
且任务完全对口）；学生 = 一个能编码**任意点云**的编码器。

```
完整场景点云 → [学生编码器] → 回归 RoMa grid 特征（教师冻结）
```

蒸馏后学生**能编码部分场景**，直接补上本课题最关键的缺口（grid 特征只对完整场景存在）。
只用完整场景训练，不需要额外标注。

### 路径 2 的后续变体

- 换 `point-transformer.scannet20` 或 `dgcnn.scannet20.an-tao`（ScanNet 原生，无
  S3DIS→ScanNet 的域差）；
- 改池化：多尺度拼接或注意力池化，而不是只取最粗层；
- 修正 `norm_pos` 为房间归一化；
- 接 `concerto-large-lp.scannet20.pointcept`（自监督 + ScanNet20，理论最合适），
  代价是先编译 `spconv`（cu128 无预编译轮子，但 nvcc 可用）。

### 路径 4：接受域差，转 benchmark/analysis 论文

## 5. 复现

```bash
# 1. 编译 CUDA 扩展（只需一次）
export PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST="8.9"
cd /root/openpoints-master/cpp/pointnet2_batch && python setup.py install
cd /root/openpoints-master/cpp/pointops && python setup.py install
pip install torch_cluster torch_scatter -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
pip install torch-pointcloud

# 2. 手工下载权重到缓存目录（官方域名不可达）
mkdir -p ~/.cache/torch-pointcloud/models/pointnext-base.s3dis-area5.openpoints
curl -L -o ~/.cache/torch-pointcloud/models/pointnext-base.s3dis-area5.openpoints/model.safetensors \
  https://hf-mirror.com/torch-pointcloud/pointnext-base.s3dis-area5.openpoints/resolve/main/model.safetensors

# 3. 编码 + 训练
python scripts/cache_indoor_backbone_features.py \
    --model-name pointnext-base.s3dis-area5.openpoints --points 8192 \
    --out data/interim/scene_feat_pointnext_s3dis.npz
python scripts/train_b_full.py --backend cached_features --tag pn_s3dis \
    --cached-features data/interim/scene_feat_pointnext_s3dis.npz --epochs 200 --batch-size 128
```
