# InternVL-U-GenMask

[魔搭权重与模型卡](https://modelscope.cn/models/PeiDeyu/InternVL-U-RefSeg) · [RefCOCO testA 指标](testA.json) · [上游 InternVL-U](https://github.com/OpenGVLab/InternVL-U/tree/018a59c1b69690a33698234128aa04e9b3f46c71)

给定一张 RGB 图和一句英文指代表达，例如 `the woman holding an umbrella`，用一次 MMDiT 前向生成黑白掩码。输出 PNG 与原图等大，白色是目标，黑色是背景。

这是独立实现的 GenMask 风格指代分割实验。视觉语言模型接收图像与文字，原图的 VAE 潜变量也进入生成解码器。训练冻结基座，仅微调 MMDiT 中六类注意力投影的 LoRA（rank 16，alpha 16，共 6,881,280 个参数）。在高噪声下学习从掩码潜变量到噪声的速度，推理时由初始噪声减去预测速度，再经 VAE 解码。

## RefCOCO UNC testA

| 步数 | mIoU | oIoU | P@0.5 | P@0.7 | P@0.9 | 空掩码 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 76.59% | 75.33% | 87.41% | 80.47% | 33.82% | 39 / 5,657 |

750 张图、5,657 条表达，评测样本与 GenMask 项目逐条对齐。输入等比例缩放并补边到 512 × 512，预测 RGB 三通道都 ≥ 128 才记为前景。去补边后用最近邻还原到原图尺寸计分。mIoU 按表达取平均，oIoU 按总交集除以总并集。未在这里评估其他语言或数据集。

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

## 完整评测和续训

按数据集许可自行准备 COCO train2014 图片和 RefCOCO UNC 标注。使用可信来源的 pickle 文件。目录中需有 `datasets/coco/train2014/`、`datasets/coco/ref/refcoco/refs(unc).p` 和 `datasets/coco/ref/refcoco/instances.json`。

```bash
python scripts/evaluate_refcoco_test.py --project . --split testA --checkpoint weights/checkpoint-10000.pt --out outputs/test10000
```

评测脚本验证数据哈希，将原始生成图、二值图、逐样本结果和汇总写入 `outputs/test10000/testA/`。默认要求 GPU 空闲显存至少 30 GiB，其中 PyTorch 分配上限为 12 GiB。

原实验使用完整的 120,624 条训练表达。前 8,000 步全局 batch 为 32，后 2,000 步为 64，累计处理 384,000 条样本。AdamW 学习率 1e-4，预热 25 步。以下示例从第 10,000 步恢复，单卡 microbatch 8，累积 8 次，继续至第 11,000 步。每次训练使用新的输出目录。

```bash
python scripts/train_refseg.py --mode train --model checkpoints/InternVL-U --data datasets/coco \
  --resume weights/checkpoint-10000.pt --allow-batch-resume --allow-performance-resume \
  --global-batch 64 --microbatch 8 --steps 11000 --save-every 1000 --packed-lengths \
  --cap-gib 24 --reserve-gib 8 --out outputs/continue11000
```

`--steps` 是目标总步数。去掉 `--resume` 及两个 `--allow-*` 参数可从基座开始训练。示例默认在线编码。原实验使用 BF16 缓存，可先运行下列命令并在训练时追加 `--latent-cache cache/refcoco512_vae_bf16_v1`。

```bash
python scripts/cache_refseg_latents.py --data datasets/coco --model checkpoints/InternVL-U --out cache/refcoco512_vae_bf16_v1
```

公开检查点保留全部 LoRA 张量、AdamW 状态、数据及噪声游标。基座与缓存路径已改为相对路径，因此检查点哈希与原始训练文件不同。训练脚本兼容原始版本的源码哈希，并在恢复时解析相对路径。代码沿用上游 [MIT 许可](LICENSE)，数据和基座请遵守各自的使用条件。
