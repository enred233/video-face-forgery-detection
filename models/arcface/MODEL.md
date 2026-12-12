# ArcFace (InsightFace buffalo_l / w600k_r50.onnx)

- 来源：InsightFace `buffalo_l.zip` (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip`)
- 输入：`(N, 3, 112, 112)` RGB 图像，归一化 `(x - 127.5) / 127.5`
- 输出：`(N, 512)` 身份表征向量（经 L2 归一化后用于参考照比对、轨迹关联及相邻帧身份抖动特征）
- 本地隔离存放路径：`D:\dl_track_cache\weights\w600k_r50.onnx`（避免大文件进入 OneDrive 同步目录）
- 文件大小与校验值：`174,383,860` 字节，SHA-256 `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`
