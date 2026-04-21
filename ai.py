from ultralytics import YOLO

# Load a model
model = YOLO(r"D:\Aimodel\runs\detect\colony_detector103\weights\best.pt")  # build a new model from YAML
model = YOLO(r"D:\Aimodel\runs\detect\colony_detector103\weights\best.pt")  # load a pretrained model (recommended for training)
model = YOLO(r"data.yaml").load(r"D:\Aimodel\runs\detect\colony_detector103\weights\best.pt")  # build from YAML and transfer weights

# Train the model
results = model.train(data="data.yaml", epochs=100, imgsz=640)