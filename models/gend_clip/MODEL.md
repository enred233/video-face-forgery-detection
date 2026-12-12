# GenD-CLIP Delta Checkpoints

- 参考论文：`docs/论文/GenD_WACV2026.pdf` (§3.1–3.2)
- 训练方式：冻结 CLIP 视觉主干 99.9%+ 权重，仅微调所有 `LayerNorm` 仿射参数 $(\gamma,\beta)$ + 二分类头 + 3 类辅助语义头（`REAL / IDENTITY_SWAP / REENACTMENT`），采用同源配对采样、对称降质增强与超球面度量损失 $\mathcal{L}_{\text{GenD}}$。
- 仓库 `models/gend_clip/` 仅保存 `< 5 MB` 的轻量增量权重 `.pt`；部署用 `gend_vit_b16.onnx` 存放于 `D:\dl_track_cache\weights\gend_vit_b16.onnx`，并可通过 `python -m data_tools.export_local_onnx` 一键重建。
