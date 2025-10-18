import os
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms
from .repo.sixd360.sixdrepnet360 import SixDRepNet360
from .repo.sixd360.utils import compute_euler_angles_from_rotation_matrices
from .repo.facefusion.yolov8face import YOLOface_8n
from .utils.io import load_image_in_cv2

class HeadPose:
    def __init__(self, **kwargs):
        if "model_dir" not in kwargs:
            kwargs["model_dir"] = os.path.join(
                os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
                "checkpoints",
                "facefusion",
            )
        if "device" not in kwargs:
            kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = kwargs["device"]
 
        self.model = SixDRepNet360(
            torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], 6
        )
        self.transformations = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        self.face_detector = YOLOface_8n(
            os.path.join(kwargs["model_dir"], "yoloface_8n.onnx")
        )
        self.load_model(
            os.path.join(kwargs["model_dir"], "6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth")
        )

    def load_model(self, model_path):
        saved_state_dict = torch.load(model_path)
        if "model_state_dict" in saved_state_dict:
            self.model.load_state_dict(saved_state_dict["model_state_dict"])
        else:
            self.model.load_state_dict(saved_state_dict)
        self.model.to(self._device)
        self.model.eval()

    def get_faces(self, cv_image):
        height, width = cv_image.shape[:2]
        boxes, _, _ = self.face_detector.detect(cv_image)
        faces = []
        k = 0.32
        for box in boxes:
            xmin, ymin, xmax, ymax = box.astype(int)
            h = ymax - ymin
            w = xmax - xmin
            xmin = xmin - int(w * k * 0.8) if xmin - int(w * k * 0.8) > 0 else 0
            ymin = ymin - int(h * 8 * 2) if ymin - int(h * 8 * 2) > 0 else 0
            xmax = xmax + int(w * k * 0.8) if xmax + int(w * k * 0.8) < width else width
            ymax = ymax + int(h * k * 1) if ymax + int(h * k * 1) < height else height
            face = cv_image[ymin:ymax, xmin:xmax]
            faces.append(face)
        return faces, boxes

    def inference(self, source_image):
        cv_image = load_image_in_cv2(source_image)
        height, width = cv_image.shape[:2]
        with torch.no_grad():
            faces, boxes = self.get_faces(cv_image)

            images = []
            for face in faces:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face = Image.fromarray(face)
                img = self.transformations(face)
                images.append(img)
            images = torch.Tensor([item.cpu().detach().numpy() for item in images]).to(
                self._device
            )
            R_pred = self.model(images)

            euler = compute_euler_angles_from_rotation_matrices(R_pred) * 180 / np.pi
            pyrs = []
            for pitch, yaw, roll in zip(euler[:, 0], euler[:, 1], euler[:, 2]):
                p_pred_deg = pitch.cpu().numpy()
                y_pred_deg = yaw.cpu().numpy()
                r_pred_deg = roll.cpu().numpy()
                pyrs.append({"pitch": float(p_pred_deg), "yaw": float(y_pred_deg), "roll": float(r_pred_deg)})
            int_boxes = []
            for box in boxes:
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                x1 = x1 if x1 > 0 else 0
                y1 = y1 if y1 > 0 else 0
                x2 = x2 if x2 < width else width
                y2 = y2 if y2 < height else height
                int_boxes.append([x1, y1, x2, y2])
            return pyrs, int_boxes

