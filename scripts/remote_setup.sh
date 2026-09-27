#!/usr/bin/env bash
# AutoDL 实例上的一次性环境配置（上传包解包后执行）。
# 用法：ssh <实例> 'bash -s' < scripts/remote_setup.sh
set -euo pipefail

PY=/root/miniconda3/bin/python3.12
WORK=/root/t3sr
DATA=/root/autodl-tmp/t3sr/interim

echo "== 1. 解包 =="
rm -rf "$WORK"
mkdir -p "$WORK"
unzip -q /root/t3sr_upload.zip -d "$WORK"
cd "$WORK"
ls -1

echo
echo "== 2. 依赖 =="
# vendored 的 OpenShape 点云塔依赖这两个，基础镜像不带
$PY -m pip install -q einops torch_redstone
$PY -c "import einops, torch_redstone, torch; print('einops', einops.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo
echo "== 3. 数据搬到数据盘（系统盘只有 30G） =="
mkdir -p "$DATA"
mv "$WORK"/data/interim/* "$DATA"/
rmdir "$WORK"/data/interim
ln -s "$DATA" "$WORK"/data/interim
ls -lh "$WORK"/data/interim

echo
echo "== 4. 结构检查 =="
find "$WORK" -maxdepth 2 -type d | sort
echo "--- 关键文件 ---"
ls -lh "$WORK"/data/weights/openshape-pointbert-vitb32-rgb/model.pt
$PY -c "
import sys; sys.path.insert(0, '$WORK/src')
from t3sr.b_zero import load_point_backbone
backbone, report = load_point_backbone('$WORK/data/weights/openshape-pointbert-vitb32-rgb/model.pt')
print('PointBERT 逐键匹配:', report['exact_match'],
      '| missing', len(report['missing_keys']), '| unexpected', len(report['unexpected_keys']))
"
echo
echo "SETUP_DONE"
