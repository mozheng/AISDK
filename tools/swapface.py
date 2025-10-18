# 使用 inswapper_128.onnx 模型进行人脸交换，并可以使用 GFPGAN 进行人脸增强。
# 这种换脸可能不像，因为人的骨架是不同的，所以原图非扩散模型换脸效果会差一些。
# 需要安装 onnxruntime 和 opencv-python 库。
import os
import cv2
import matplotlib.pyplot as plt  ###如无则pip安装

from .utils.io import load_image_in_cv2

from .repo.facefusion.yolov8face import YOLOface_8n
from .repo.facefusion.face_68landmarks import face_68_landmarks
from .repo.facefusion.face_recognizer import face_recognize
from .repo.facefusion.face_swap import swap_face
from .repo.facefusion.face_enhancer import enhance_face


class SwapFace:
    def __init__(self, **kwargs):
        if "model_dir" not in kwargs:
            kwargs["model_dir"] = os.path.join(
                os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
                "checkpoints",
                "facefusion",
            )
        
        self.detect_face_net = YOLOface_8n(os.path.join(kwargs["model_dir"], "yoloface_8n.onnx"))
        self.detect_68landmarks_net = face_68_landmarks(
            os.path.join(kwargs["model_dir"], "2dfan4.onnx")
        )
        self.face_embedding_net = face_recognize(
            os.path.join(kwargs["model_dir"], "arcface_w600k_r50.onnx")
        )
        self.swap_face_net = swap_face(
            os.path.join(kwargs["model_dir"], "inswapper_128.onnx"),
            os.path.join(kwargs["model_dir"], "model_matrix.npy"),
        )
        self.enhance_face_net = enhance_face(
            os.path.join(kwargs["model_dir"], "gfpgan_1.4.onnx")
        )

    def zoom_in_face(self, cv_target_image, face_box, radio:int=4):
        left,upper,right,down = face_box
        x = int(left)
        y = int(upper)
        w = int(right - left)
        h = int(down - upper)
        height,width = cv_target_image.shape[:2]
        x1 = 0 if int(x-w/2) < 0 else int(x-w/2)
        y1 = 0 if int(y-h/2) < 0 else int(y-h/2)
        x2 = int(width) if int(right+w/2) > width else int(right+w/2)
        y2 = int(height) if int(down+h/2) > height else int(down+h/2)
        raw_pos = [x1,y1,x2,y2]
        face = cv_target_image[y1:y2, x1:x2]
        face = cv2.resize(face, ((x2-x1)*radio, (y2-y1)*radio))
        new_bounding_box = [(x-x1)*radio,(y-y1)*radio,(x-x1+w)*radio, (y-y1+h)*radio]
        return face, raw_pos, new_bounding_box
    
    def only_enhance(self, source_image):
        # gfpan主人脸高清重绘
        cv_source_image = load_image_in_cv2(source_image)
        boxes, _, _ = self.detect_face_net.detect(cv_source_image)
        position = 0  ###一张图片里可能有多个人脸，这里只考虑1个人脸的情况
        bounding_box = boxes[position]

        _, target_landmark_5 = self.detect_68landmarks_net.detect(
            cv_source_image, bounding_box
        )
        result = self.enhance_face_net.process(cv_source_image, target_landmark_5)
        return result
    
    def detect_face(self, cv_source_image):
        # 人脸检测
        boxes, kpts, scores = self.detect_face_net.detect(cv_source_image)
        return boxes, kpts, scores
    
    def inference(self, source_image, target_image):
        # inswapper 换脸
        cv_source_image = load_image_in_cv2(source_image)
        cv_target_image = load_image_in_cv2(target_image)
        boxes, _, _ = self.detect_face_net.detect(cv_source_image)
        position = 0  ###一张图片里可能有多个人脸，这里只考虑1个人脸的情况
        bounding_box = boxes[position]
        _, face_landmark_5of68 = self.detect_68landmarks_net.detect(
            cv_source_image, bounding_box
        )
        source_face_embedding, _ = self.face_embedding_net.detect(
            cv_source_image, face_landmark_5of68
        )
        boxes, _, _ = self.detect_face_net.detect(cv_target_image)
        position = 0  ###一张图片里可能有多个人脸，这里只考虑1个人脸的情况
        bounding_box = boxes[position]
        cv_face, pos, new_bounding_box = self.zoom_in_face(cv_target_image, bounding_box)
        _, target_landmark_5 = self.detect_68landmarks_net.detect(
            cv_face, new_bounding_box
        )
        swapimg = self.swap_face_net.process(
            cv_face, source_face_embedding, target_landmark_5
        )
        resultimg = self.enhance_face_net.process(swapimg, target_landmark_5)
        
        x1,y1,x2,y2 = pos[:4]
        face = cv2.resize(resultimg, (x2-x1,y2-y1))
        cv_target_image[y1:y2,x1:x2] = face
        # cv2.imwrite("result.jpg", cv_target_image) 
        return cv_target_image


if __name__ == "__main__":
    source_path = "/Users/mozheng/Documents/工作/workspace/tryon_experiment/images/faces"
    target_path = "/Users/mozheng/Documents/工作/workspace/tryon_experiment/images/images"

    fs = SwapFace()
    face_path = os.path.join(source_path, "lyf_left.jpg")
    image_path = os.path.join(target_path, "e822074d.png")
    res = fs.inference(cv2.imread(face_path), cv2.imread(image_path))
    cv2.imwrite("result.jpg", res)