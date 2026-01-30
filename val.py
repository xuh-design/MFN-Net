from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

model = YOLO(r"runs/detect/train/weights/best.pt")
model.val(data=r"data.yaml", 
          batch=1, 
          save_json=True, 
          save_txt=False
          )  