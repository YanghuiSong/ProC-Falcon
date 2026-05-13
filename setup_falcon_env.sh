#!/bin/bash
# ============================================================
# Falcon-Perception 遥感分割评测环境搭建脚本
# 在 Linux 服务器上运行
# ============================================================
set -e

echo "========================================"
echo " Step 1: 创建 conda 环境"
echo "========================================"
conda create -n falcon_perception python=3.12 -y
conda activate falcon_perception

# 配置 conda 镜像（如需要，取消注释）
# conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
# conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/

echo "========================================"
echo " Step 2: 安装 PyTorch 2.11+ (CUDA 12.4)"
echo "========================================"
# 请根据服务器 CUDA 驱动版本选择合适的命令:
# CUDA 12.4 / 12.6:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 如果 CUDA 驱动 >= 570.x (CUDA 12.8):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "========================================"
echo " Step 3: 安装 Triton (GPU Kernel 编译器)"
echo "========================================"
pip install triton

echo "========================================"
echo " Step 4: 安装 Falcon-Perception 核心依赖"
echo "========================================"
pip install einops>=0.8.1 tokenizers>=0.21.0 safetensors>=0.7.0
pip install datasets>=4.5.0 tyro>=1.0.3 scipy>=1.15.3
pip install hf-transfer hf-xet

echo "========================================"
echo " Step 5: 安装 Falcon-Perception 包"
echo "========================================"
# 进入项目目录
cd /path/to/ProC-Falcon/Falcon-Perception
# --no-deps 避免覆盖已安装的 torch
pip install -e ".[torch]" --no-deps

echo "========================================"
echo " Step 6: 安装 mmsegmentation 和 mmengine"
echo "========================================"
cd /path/to/ProC-Falcon
pip install -e ./mmengine
pip install -e ./mmseg

# 如果上面命令报错，改为从 pip 安装：
# pip install mmengine mmsegmentation

echo "========================================"
echo " Step 7: 其他依赖"
echo "========================================"
pip install openpyxl matplotlib opencv-python pycocotools

echo "========================================"
echo " Step 8: 下载 Falcon-Perception 模型"
echo "========================================"
mkdir -p /path/to/models
python -c "
from huggingface_hub import snapshot_download
print('正在下载 tiiuae/Falcon-Perception (约 6-8 GB)...')
snapshot_download('tiiuae/Falcon-Perception',
                   local_dir='/path/to/models/falcon-perception')
print('下载完成！')
"

echo ""
echo "========================================"
echo " 环境搭建完成！"
echo "========================================"
echo ""
echo "使用方式："
echo "  conda activate falcon_perception"
echo ""
echo "单图测试："
echo "  python test_falcon_segmentor.py \\"
echo "      --image /path/to/image.jpg \\"
echo "      --classes configs/cls_vaihingen.txt \\"
echo "      --model-path /path/to/models/falcon-perception \\"
echo "      --device cuda:0"
echo ""
echo "完整评测："
echo "  python eval.py configs/cfg_falcon_vaihingen.py"
echo ""
