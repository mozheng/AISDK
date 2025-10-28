import os
from .repo.facefusion.yolov8face import YOLOface_8n
from .utils.io import load_image_in_cv2


class YOLOFace():
    def __init__(self, conf_thres=0.5, iou_thresh=0.4, **kwargs):
        if "model_dir" not in kwargs:
            kwargs["model_dir"] = os.path.join(
                os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
                "checkpoints",
                "facefusion",
            )
        
        self.model = YOLOface_8n(os.path.join(kwargs["model_dir"], "yoloface_8n.onnx"),
                                 conf_thres=0.5, 
                                 iou_thresh=0.4)
    def inference(self, image):
        image = load_image_in_cv2(image)
        boxes, kpts, scores = self.model.detect(image)
        return boxes, kpts, scores