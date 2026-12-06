# FaceForensics++ 样例

请从 [FaceForensics++ 官方入口](https://github.com/ondyari/FaceForensics#faceforensics-dataset)申请访问。取得数据后保留原始相对目录，将下列文件放在本目录。掩码只用于事后检验主体位置，不输入伪造分类器。

| 本目录下的路径 | 视频名称（省略 `.mp4`） |
| --- | --- |
| `original_sequences/youtube/c23/videos/` | 469、481、585、599 |
| `manipulated_sequences/Deepfakes/c23/videos/` | 469_481、481_469、585_599、599_585 |
| `manipulated_sequences/Deepfakes/masks/videos/` | 同上 |
| `manipulated_sequences/{FaceSwap,FaceShifter,Face2Face}/c23/videos/` | 每种方法各有 585_599、599_585 |
| `manipulated_sequences/NeuralTextures/c23/videos/` | 585_599 |

这四个源视频只能用于流程验证和观察样例。视频与其派生版本不能随机拆帧充当独立的训练、测试样本。
