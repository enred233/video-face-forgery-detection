# 第一阶段人脸定位

模型文件为 `face_detection_yunet_2023mar.onnx`，来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)。这是 YuNet 的浮点预训练权重，可在 CPU 上逐帧运行。使用条款见同目录的 [LICENSE](LICENSE)。

文件大小为 232,589 字节。[官方文件页](https://huggingface.co/opencv/face_detection_yunet/blob/main/face_detection_yunet_2023mar.onnx)公布的 SHA-256 为 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`。

## 从视频帧读取人脸框和关键点

下面的 Python 片段以项目根目录为工作目录，使用 OpenCV 4.12。传入 OpenCV 解码得到的 BGR 帧。处理多个帧时应复用同一个检测器。

```python
import cv2

detector = cv2.FaceDetectorYN.create(
    "models/yunet/face_detection_yunet_2023mar.onnx", "",
    (320, 320), score_threshold=0.9, nms_threshold=0.3, top_k=5000
)

def locate_faces(frame_bgr):
    height, width = frame_bgr.shape[:2]
    detector.setInputSize((width, height))
    _, rows = detector.detect(frame_bgr)
    if rows is None:
        return []
    return [
        {
            "bbox_xywh": row[:4].tolist(),
            "landmarks": row[4:14].reshape(5, 2).tolist(),
            "face_detection_score": float(row[14]),
        }
        for row in rows
    ]
```

每个返回值对应一张检测到的脸。框为原帧像素坐标，格式是左上角横坐标、纵坐标、宽、高。关键点顺序见 [OpenCV 接口文档](https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html)。`face_detection_score` 表示检测器对“这里有一张脸”的信心。第二阶段的换脸分数应由独立分类器填写。
