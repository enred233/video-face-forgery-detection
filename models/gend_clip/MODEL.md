# GenD-CLIP 正式主力增量权重 (`models/gend_clip/`)

本目录**仅保留最终选定的端云两档正式模型**（`< 1 MB` 增量权重），单帧消融对比变体已全部归档至 `models/ablations/gend_clip/`：
- **`gend_vit_b16_delta.pt`**：端侧主力（`CLIP ViT-B/16` 主干冻结，仅微调 `0.0510%` `LayerNorm` 与分类头，配合 CLIP 特征 L2 归一化 + 真假配对同步模糊/压缩数据增强；端侧 ONNX / `INT8` 权重见外置缓存）；
- **`gend_l14_sym_delta.pt`**：云端高精档（`CLIP ViT-L/14` 主干冻结，仅微调 `0.0355%` `LayerNorm` 与分类头，同上完整配置，进一步提升对未见 `FaceShifter` 与微弱唇动伪造的召回率）。

参考论文：`docs/论文/GenD_WACV2026.pdf` (§3.1–3.2)。
