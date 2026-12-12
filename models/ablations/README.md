# 消融实验与通道剪枝对照权重 (`models/ablations/`)

本目录仅用于复现 **实验 1（单帧主干消融）**、**实验 2（时序结构消融）** 和 **实验 7（轻量化通道剪枝）**，**系统推理主程序与工作台均不会加载这里的文件**。

| 子目录 | 文件 | 对应对照实验 |
| :--- | :--- | :--- |
| `gend_clip/` | `clip_b16_lp_delta.pt`、`clip_b16_lora1_delta.pt`、`clip_b16_ln_delta.pt`、`gend_b16_nosym_delta.pt`、`gend_b16_sym_delta.pt` | 实验 1：对比证明 `LayerNorm 微调 + CLIP 特征 L2 归一化 + 真假配对同步模糊/压缩增强` 跨库泛化最优 |
| `track_tempo/` | `track_tempo_tcn_full.pt`、`track_tempo_transformer_full.pt`、`track_tempo_bigru_no_qgate.pt`、`track_tempo_bigru_no_diff.pt` | 实验 2：对比证明 `BiGRU + 6 项质量指标帧加权 + 相邻帧特征变化量` 最稳、频闪最低 |
| `track_tempo/` | `track_tempo_bigru_h32.pt`、`track_tempo_bigru_h16.pt` | 实验 7：端侧轻量级通道剪枝效率-精度权衡实验 |
