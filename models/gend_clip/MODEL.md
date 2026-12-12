# GenD-CLIP 正式主力增量权重 (`models/gend_clip/`)

本目录**仅保留最终选定的端云两档正式模型**（`< 1 MB` 增量权重），单帧消融对比变体已全部归档至 `models/ablations/gend_clip/`：
- **`gend_vit_b16_delta.pt`**：端侧主力 (`CLIP ViT-B/16` + LN-Tuning + 超球面度量损失 + 对称退化增强；部署 ONNX / `INT8` 见外置缓存或微信 `02` 包)；
- **`gend_l14_sym_delta.pt`**：云端高精档 (`CLIP ViT-L/14` + 同上完整配置，进一步攻克未见 `FaceShifter` 与微弱唇动伪造)。

参考论文：`docs/论文/GenD_WACV2026.pdf` (§3.1–3.2)。
