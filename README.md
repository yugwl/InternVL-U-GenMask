# InternVL-U-GenMask

[魔搭权重与模型卡](https://modelscope.cn/models/PeiDeyu/InternVL-U-RefSeg) · [RefCOCO testA 指标](testA.json) · [上游 InternVL-U](https://github.com/OpenGVLab/InternVL-U/tree/018a59c1b69690a33698234128aa04e9b3f46c71)

给定一张 RGB 图和一句英文指代表达，例如 `the woman holding an umbrella`，用一次 MMDiT 前向生成黑白掩码。输出 PNG 与原图等大，白色是目标，黑色是背景。

这是独立实现的 GenMask 风格指代分割实验。视觉语言模型接收图像与文字，原图的 VAE 潜变量也进入生成解码器。训练冻结基座，仅微调 MMDiT 中六类注意力投影的 LoRA（rank 16，alpha 16，共 6,881,280 个参数）。在高噪声下学习从掩码潜变量到噪声的速度，推理时由初始噪声减去预测速度，再经 VAE 解码。

## RefCOCO UNC testA

| 步数 | mIoU | oIoU | P@0.5 | P@0.7 | P@0.9 | 空掩码 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 76.59% | 75.33% | 87.41% | 80.47% | 33.82% | 39 / 5,657 |

750 张图、5,657 条表达，评测样本与 GenMask 项目逐条对齐。输入等比例缩放并补边到 512 × 512，预测 RGB 三通道都 ≥ 128 才记为前景。去补边后用最近邻还原到原图尺寸计分。mIoU 按表达取平均，oIoU 按总交集除以总并集。此表记录早期推理 batch 1 的单独测试。

## 环境和下载

使用 Linux、Python 3.11、支持 BF16 的 NVIDIA GPU 和兼容的 CUDA 12.4 工具链。从仓库根目录执行命令。编译 FlashAttention 需要 nvcc。

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt packaging ninja wheel modelscope
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python scripts/download_model.py
modelscope download --model PeiDeyu/InternVL-U-RefSeg --local_dir weights
(cd weights && sha256sum -c ../SHA256SUMS)
```

`scripts/download_model.py` 下载冻结的 [OpenGVLab/InternVL-U](https://huggingface.co/OpenGVLab/InternVL-U) 到 `checkpoints/InternVL-U`，固定版本为 `f012d760e69712bb47f7d3d09a24280f346cee01`。魔搭仓库提供推理用 LoRA 和可续训的训练状态，两者均依赖基座。

## 单图推理

将 `example.jpg` 换成自己的图片。只需要基座和 `weights/adapter_model.safetensors`，无需数据集。

```bash
python scripts/infer_mask.py --image example.jpg --text "the woman holding an umbrella" --out mask.png
```

传入原始表达即可，脚本会补全提示词。默认随机种子是 42，复现测试样本时加上 `--image-id` 指定 COCO 数字 ID，初始噪声种子为 42 加图像 ID。

## 数据集下载与准备

单图推理可跳过本节。训练与评测使用 [COCO train2017](https://cocodataset.org/#download) 图片和 [PaDT-MLLM/RefCOCO 固定版本](https://huggingface.co/datasets/PaDT-MLLM/RefCOCO/tree/63c2c228081b35e6023f903e1adbebbacc09d0a2) 中的 RefCOCO UNC 标注。只用 RefCOCO train 更新参数，val 用于开发检查，testA 和 testB 用于测试。本次未混入 RefCOCO+ 或 RefCOCOg。

在 [代码仓库](https://github.com/yugwl/InternVL-U-GenMask) 根目录用 Linux Bash 执行。图片压缩包约 19.3 GB，若已有解压的 train2017，可直接将它放在 `datasets/coco/train2017` 并跳过图片下载和解压两行。训练脚本沿用 `train2014` 这个目录名，软链接让它读取 train2017 中按 12 位图像 ID 命名的 JPEG，无需再下载 2014 图片。

```bash
set -euo pipefail
mkdir -p datasets/coco datasets/padt
curl -fL --retry 5 -C - https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip -o datasets/train2017.zip
unzip -qn datasets/train2017.zip -d datasets/coco
if [ ! -e datasets/coco/train2014 ] && [ ! -L datasets/coco/train2014 ]; then
  ln -s train2017 datasets/coco/train2014
fi
base=https://huggingface.co/datasets/PaDT-MLLM/RefCOCO/resolve/63c2c228081b35e6023f903e1adbebbacc09d0a2
for split in train val testA testB; do
  file="refcoco_${split}.json"
  curl -fL --retry 5 "$base/$file" -o "datasets/padt/$file"
done
python scripts/prepare_refcoco.py
```

转换脚本按 train、val、testA、testB 的顺序为每条表达编号，并合并同一图像中相同的掩码。四份文件都要下载，才能复现检查点记录的标注顺序和 SHA-256。脚本会校验源文件、图片路径及两份输出的哈希，遇到不同版本的已有标注会停止。已有其他数据集时请使用独立目录，避免覆盖。

```text
datasets/coco/
├── train2017/                  # 例如 000000098304.jpg
├── train2014 -> train2017
└── ref/refcoco/
    ├── instances.json
    └── refs(unc).p
```

应得到 train 120,624 条、val 10,834 条、testA 5,657 条、testB 5,095 条，共 19,994 张图。转换成功时会打印 `RefCOCO UNC hashes match the step 10000 checkpoint.`。

## Batch size 与训练轮次

每条样本包含一张图片、一条指代表达及对应的目标掩码。同一张图可以出现多次。**1 个 epoch 按训练集的 120,624 条表达计算**。每个 step 表示一次优化器更新，全局 batch size = GPU 数 × 每卡 microbatch × 梯度累积次数。

| 阶段 | step 范围 | GPU 数 | 每卡 microbatch | 累积次数 | 全局 batch size | 处理样本数 | 折合 epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 从 InternVL-U 基座开始 | 1–8,000 | 2 | 16 | 1 | 32 | 256,000 | 2.1223 |
| 从第 8,000 步续训 | 8,001–10,000 | 1 | 8 | 8 | 64 | 128,000 | 1.0611 |
| 合计 | 10,000 次更新 | | | | | 384,000 | **3.1834** |

训练按总步数停止。第二阶段保留 AdamW 状态和采样进度，每轮重新打乱顺序。最终共完成 3 个整轮，又处理了第 4 轮的 22,128 条表达，约占这一轮的 18.34%。学习率为 1e-4，最初 25 步预热，切换 batch size 时不重新预热。独立的 batch 1024、500 步实验未计入这份权重。

## 复现三个验证集和五个测试集

先完成上面的 RefCOCO 数据准备，再执行以下命令。RefCOCO+ 和 RefCOCOg 共用同一个图片目录。为复现 GenMask 的编号，需要下载每个数据集的全部标注。评测脚本只对指定的 val、testA、testB 或 test 表达生成结果，额外下载的 train 标注用于转换编号，不用于更新权重。

```bash
set -euo pipefail
base=https://huggingface.co/datasets/PaDT-MLLM/RefCOCO/resolve/63c2c228081b35e6023f903e1adbebbacc09d0a2
for name in refcoco+ refcocog; do
  splits=(train val testA testB)
  if [[ "$name" == refcocog ]]; then splits=(train val test); fi
  for split in "${splits[@]}"; do
    file="${name}_${split}.json"
    curl -fL --retry 5 "$base/$file" -o "datasets/padt/$file"
  done
  python scripts/prepare_refcoco.py --dataset "$name"
done
python scripts/validate_refseg.py --suite all --batch 16
python scripts/validate_refseg.py --suite all --batch 16 --audit
```

单卡按顺序推理，默认要求至少 42 GiB 空闲显存，PyTorch 分配上限 24 GiB。也可把两条命令中的 `all` 同时改为 `val` 或 `test`。双卡时分别在两张卡上运行推理命令，追加 `--world 2 --rank 0` 和 `--world 2 --rank 1`，两者完成后只运行一次 CPU 审计。每个分块包括最多 128 条表达，重复运行会跳过已完成的分块。更换推理 batch 时请使用新的 `--out` 目录。

默认输出到 `outputs/validation10000/`。例如 `refcoco/` 对应 RefCOCO val，`refcoco+_testA/` 对应 RefCOCO+ testA。脚本将原图尺寸的二值预测按位压缩保存，审计时重新解码掩码、计算交并集并核对表达顺序。每个划分的 `metrics.json` 保存汇总，`per_expression.json` 保存逐条记录，`train_image` 表示该图像 ID 是否在 RefCOCO train 出现。

## 复现早期单独评测（batch 1）

```bash
python scripts/evaluate_refcoco_test.py --project . --split testA --checkpoint weights/checkpoint-10000.pt --out outputs/test10000
```

评测脚本验证数据哈希，将原始生成图、二值图、逐样本结果和汇总写入 `outputs/test10000/testA/`。默认要求 GPU 空闲显存至少 30 GiB，其中 PyTorch 分配上限为 12 GiB。

## 从基座复现两阶段训练

先按上文下载基座和数据。下面把第一阶段的多次接续合并为一次双卡任务，保留相同的全局 batch 和更新次数。每次训练使用新的输出目录。原实验使用 BF16 VAE 缓存，先生成一次，两个阶段共用。

```bash
set -euo pipefail
cache=cache/refcoco512_vae_bf16_v1
python scripts/cache_refseg_latents.py --data datasets/coco --model checkpoints/InternVL-U --out "$cache"
common=(--mode train --model checkpoints/InternVL-U --data datasets/coco --save-every 1000 --packed-lengths --latent-cache "$cache")
torchrun --standalone --nproc_per_node=2 scripts/train_refseg.py "${common[@]}" \
  --global-batch 32 --microbatch 16 --steps 8000 --out outputs/stage1
python scripts/train_refseg.py "${common[@]}" \
  --resume outputs/stage1/checkpoint-8000.pt --allow-world-resume --allow-batch-resume --allow-performance-resume \
  --global-batch 64 --microbatch 8 --steps 10000 --cap-gib 16 --reserve-gib 8 --out outputs/stage2
```

`--steps` 指目标总步数。第二阶段传入 10000，从 8000 恢复后再执行 2000 次更新。每 1000 步保存一次，最终文件为 `outputs/stage2/checkpoint-10000.pt`。脚本会根据卡数和 microbatch 自动计算累积次数。

## 在公开权重上继续训练

以下为额外训练 1,000 步的可选示例，不计入已发布的 10,000 步。单卡全局 batch 为 64，在线编码图像和掩码，无需提前构建缓存。

```bash
python scripts/train_refseg.py --mode train --model checkpoints/InternVL-U --data datasets/coco \
  --resume weights/checkpoint-10000.pt --allow-batch-resume --allow-performance-resume \
  --global-batch 64 --microbatch 8 --steps 11000 --save-every 1000 --packed-lengths \
  --cap-gib 24 --reserve-gib 8 --out outputs/continue11000
```

公开检查点保留全部 LoRA 张量、AdamW 状态、数据及噪声游标。基座与缓存路径已改为相对路径，因此检查点哈希与原始训练文件不同。训练脚本兼容原始版本的源码哈希，并在恢复时解析相对路径。代码沿用上游 [MIT 许可](LICENSE)，数据和基座请遵守各自的使用条件。
