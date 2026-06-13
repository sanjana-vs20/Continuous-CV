from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="VisionLoopAI.yolov8/data.yaml",
    epochs=10,
    imgsz=640
)

