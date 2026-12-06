# DeepfakeBench EfficientNet-B4

本目录中的 `effnb4_best.pth` 来自 [DeepfakeBench 官方 v1.0.1 发布页](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)。模型将单张人脸分为真实和伪造两类。

- [权重文件](https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/effnb4_best.pth)共 70,979,261 字节。
- 本地 SHA-256 为 `74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f`，与[独立镜像的同名文件](https://huggingface.co/ADPer/verity-weights/blob/main/deepfakebench/effnb4_best.pth)记录一致。官方发布 API 提供文件大小，未提供 SHA-256。
- 使用 `torch.load(..., map_location="cpu", weights_only=True)` 读取，文件含 706 项模型参数和缓冲区，分类层权重形状为 `[2, 1792]`。

[作者的配置](https://github.com/SCLBD/DeepfakeBench/blob/main/training/config/detector/efficientnetb4.yaml)使用 256 × 256 RGB 人脸，各通道均值与标准差均为 0.5。[网络定义](https://github.com/SCLBD/DeepfakeBench/blob/main/training/networks/efficientnetb4.py)包含不补零的首个卷积层和独立的二分类头。[推理代码](https://github.com/SCLBD/DeepfakeBench/blob/main/training/detectors/efficientnetb4_detector.py)取 softmax 输出的第 1 类（下标从 0 计）作为伪造分数。模型的伪造标签同时涵盖身份替换和表情修改。
关于训练范围，[DeepfakeBench 论文表 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/0e735e4b4f07de483cbe250130992726-Paper-Datasets_and_Benchmarks.pdf#page=6)报告了在 FF++ c23（包含四类伪造）上训练的基准结果。单独发布的权重只包含模型参数。与权重同标签的[B4 示例配置](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/efficientnetb4.yaml#L15-L24)写有 `train_dataset: [FF-NT]`，并允许在命令行覆盖；[发布说明](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)未给出生成该文件的训练命令或清单。无法独立确认这个下载文件确实使用了论文基准的全部四种方法。本地实验直接记录该文件的实际输出。
