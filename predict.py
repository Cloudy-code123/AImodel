from ultralytics import YOLO

# Load a model
model = YOLO(r"D:\Aimodel\runs\detect\colony_detector103\weights\best.pt")

# Predict with the model
results = model(r"D:\Aimodel\data\sp11_img01_jpg.rf.65a513dca49f7d78615a99e80097de6e.jpg", show=True, save=True , conf = 0.125)

# Access the results
for result in results:
    xywh = result.boxes.xywh
    xywhn = result.boxes.xywhn
    xyxy = result.boxes.xyxy
    xyxyn = result.boxes.xyxyn
    names = [result.names[cls.item()] for cls in result.boxes.cls.int()]
    confs = result.boxes.conf

    # ✅ ADD THESE LINES TO COUNT
    total_count = len(result.boxes)
    print(f"Total detections: {total_count}")

    # Optional: count per class
    from collections import Counter
    class_counts = Counter(names)
    for species, count in class_counts.items():
        print(f"  {species}: {count}")

    # Optional: average confidence
    avg_conf = confs.mean().item()
    print(f"Average confidence: {avg_conf:.5f}")