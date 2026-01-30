from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':
   model = YOLO(r"F:\001\four\86\jieguo3\danbackbone2\backbone\YOLO-multimodal\YOLO-multimodal\improve_multimodal\yolov12\three.yaml")  # 多模态模型
   model.train(data=r"data.yaml",  # 数据集路径
            batch=4,
            epochs=300,
            amp=False,
            workers=4,
            optimizer='AdamW',
            lr0=0.001,
            device='0',
            save_period = 10
            )  