from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')


model = YOLO(r"F:\001\four\86\runs\detect\train11\weights\best.pt")
model.predict(source=r"F:\001\four\86\jieguo3\danbackbone2\backbone\YOLO-multimodal\YOLO-multimodal\datasets\LLVIP\LLVIP\images\val\200080.jpg", # 测试图像，指定可见光图像，会自动读取红外图像
              save=True
              )