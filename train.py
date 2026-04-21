from ultralytics import YOLO

model = YOLO(r"D:\Aimodel\runs\detect\colony_detector103\weights\best.pt")

model.train(
    data=r"D:\Aimodel\dataset\full.v1i.yolov11\data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="colony_detector10"
)