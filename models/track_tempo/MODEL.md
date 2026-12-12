# TrackTempoNet 正式主力权重 (`models/track_tempo/`)

本目录**仅保留最终选定的端云两档正式模型**，时序结构消融与通道剪枝变体已全部归档至 `models/ablations/track_tempo/`：
- **`track_tempo_bigru_full.pt`**：端侧主力（适配 `B/16` 768 维特征，2 层 `BiGRU (hidden=64)` + 基于 6 项基础人脸质量指标的帧加权 + 相邻帧特征变化量 + `50%` 参考照随机丢弃）；
- **`track_tempo_l14_bigru.pt`**：云端高精档（适配 `L/14` 1024 维特征，结构同上）。
