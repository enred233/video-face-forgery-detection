# 消融实验与通道剪枝对照权重 (`models/ablations/`)

本目录仅用于复现 **实验 1（单帧主干消融）**、**实验 2（时序结构消融）** 和 **实验 7（轻量化通道剪枝）**，**系统推理主程序与工作台均不会加载这里的文件**。

| 子目录 | 文件 | 对应对照实验 |
| :--- | :--- | :--- |
| `gend_clip/` | `clip_b16_lp_delta.pt`、`clip_b16_lora1_delta.pt`、`clip_b16_ln_delta.pt`、`gend_b16_nosym_delta.pt`、`gend_b16_sym_delta.pt`（训练同源副本）及 `.done` 标记 | 实验 1：证明 `LN-Tuning + 超球面损失 + 对称退化` 最优 |
| `track_tempo/` | `track_tempo_tcn_full.pt`、`track_tempo_transformer_full.pt`、`track_tempo_bigru_no_qgate.pt`、`track_tempo_bigru_no_diff.pt` | 实验 2：证明 `BiGRU + 6D 画质门控 + 帧间差分` 最优 |
| `track_tempo/` | `track_tempo_bigru_h32.pt`、`track_tempo_bigru_h16.pt` | 实验 7：端侧轻量级通道剪枝帕累托曲线 |
