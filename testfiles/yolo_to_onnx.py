from ultralytics import YOLO

model = YOLO('yolo11n.pt')

model.export(format='onnx', 
            batch=1, 
            device='cpu', 
            simplify=True, 
            imgsz=640, 
            dynamic=True)