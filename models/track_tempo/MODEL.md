# TrackTempoNet Checkpoints

- 架构：Stage-3 画质门控时序融合网络，输入 64 维线性投影伪造表征、静态 logits、一阶帧间特征差分、6 维几何画质向量 $q_t$ 与 4 维身份参考信号（训练期施加 50% Reference Dropout 实现定向维权与通用鉴伪双模式兼容）。
- 仓库 `models/track_tempo/` 存放主力 `2-Layer BiGRU (hidden=64)` 及消融变体（`1D-TCN`、`Transformer`、`w/o Quality Gate`、`w/o Frame Diff`）权重。
