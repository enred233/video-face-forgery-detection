# 模型目录说明：正式主力模型 vs 消融对照权重

> **给组员与 PPT 制作者的导读**：汇报主线只需重点讲解**“一、系统最终选定的正式主力模型”**的完整逻辑链路；`ablations/` 里的变体仅作为实验 1 / 2 / 7“为什么最终选这套架构”的佐证，汇报时一笔带过即可。

---

## 一、系统最终选定的正式主力模型（主流程默认加载，汇报重点）

| 流水线阶段 | 模型 / 参数文件 | 所在位置 | 核心作用 |
| :--- | :--- | :--- | :--- |
| **Step 1 人脸检测与认人** | `face_detection_yunet_2023mar.onnx` + `w600k_r50.onnx` | `models/yunet/` + 外置权重包 `02` | 多脸定位、5 点对齐与 `ArcFace` 512 维身份嵌入 |
| **Branch A 全生成 AIGC 路由（姜承昊）** | `qcf568/DefakerOne2` (`preview`, `Qwen3.5-2B`) | HuggingFace + `outputs/exp6_cascade_routing/defaker_video_scores.jsonl` | 整帧 `2 FPS` + `8s/2s` 滑窗判断全画面 AI 生成视频并直接拦截 |
| **Branch B 第 2 步单帧鉴伪（端侧 / 云端）** | **`gend_vit_b16_delta.pt`**（端侧主力）<br>**`gend_l14_sym_delta.pt`**（云端高精） | `models/gend_clip/` *(端侧 ONNX/INT8 在外置缓存)* | CLIP 特征 L2 归一化（冻结主干、仅微调 `0.0355%~0.0510%` 的 `LayerNorm` 层与分类头做有监督真假分类，参考 GenD 论文）+ 真假配对同步模糊/压缩数据增强 |
| **Branch B 第 3 步时序定位（端侧 / 云端）** | **`track_tempo_bigru_full.pt`**（端侧主力）<br>**`track_tempo_l14_bigru.pt`**（云端高精） | `models/track_tempo/` | 2 层双向 `BiGRU` + 基于人脸清晰度/姿态（6 项基础图像质量指标）的帧加权 + 相邻帧特征变化量 + `50%` 参考照随机丢弃 |
| **Branch B 第 4 步校准与区间提取** | **`calibration_params.json`**（端侧）<br>**`calibration_params_l14.json`**（云端） | `models/calibration/` | 温度缩放校准虚高概率 + 按验证集真实视频 `5%`（均衡档）或 `1%`（严格档）误报率分位数标定报警阈值 + 高低双阈值提取篡改时间段 `[t_start, t_end]` |

> `models/deepfakebench_b4/` 为课程起点给定的 **`Baseline 0`（EfficientNet-B4）** 外部基线参考，仅用于对比实验。

---

## 二、`models/ablations/` 子目录（消融与剪枝对比权重，主系统不加载）

为了保证对照表（实验 1、实验 2、实验 7）可一键复现，消融与剪枝对比权重已统一归档至 **[models/ablations/](ablations/)**，不混在主力目录中干扰阅读。
