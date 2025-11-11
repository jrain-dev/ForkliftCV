from ultralytics import YOLO

model = YOLO('yolov8n.pt')

model.export(format='openvino')

ov_model = YOLO("yolov8n_openvino_model/")
