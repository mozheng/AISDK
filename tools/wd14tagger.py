
import csv
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from tqdm import tqdm

from .utils.io import load_image_in_cv2

# from wd14 tagger
IMAGE_SIZE = 448
# wd-v1-4-swinv2-tagger-v2 / wd-v1-4-vit-tagger / wd-v1-4-vit-tagger-v2/ wd-v1-4-convnext-tagger / wd-v1-4-convnext-tagger-v2


class WordTags:
    def __init__(self, wordtags_path):
        with open(wordtags_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            line = [row for row in reader]
            header = line[0]  # tag_id,name,category,count
            rows = line[1:]
        assert header[0] == "tag_id" and header[1] == "name" and header[2] == "category", f"unexpected csv format: {header}"

        # rating_tags = [row[1] for row in rows[0:] if row[2] == "9"] # 一般性动作
        self.general_tags = [row[1] for row in rows[0:] if row[2] == "0"] # 人的动作与物，特征
        # character_tags = [row[1] for row in rows[0:] if row[2] == "4"] # 大部分动漫角色
        self.general_tags = [tag.replace("_", " ") if len(tag) > 3 else tag for tag in self.general_tags]
        

class WD14Tagger:
    """
    文本处理类，用于加载模型和配置文本处理的参数。
    
    参数:
    model_location: 模型存储的目录路径，用于加载模型文件。
    undesired_tags: 不希望处理的标签列表，默认为空列表。
    """
    def __init__(self, undesired_tags=[], **kwargs):
        if "model_dir" not in kwargs:
            kwargs["model_dir"] = os.path.join(
                os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
                "checkpoints",
                "wd14",
            )
        
        # 加载模型文件，模型文件名应为"model.onnx"
        self.load_model(os.path.join(kwargs["model_dir"], "model.onnx"))
        # 设置通用阈值，用于判断是否处理文本
        self.general_threshold = 0.35
        # 设置字符级别阈值，用于判断是否处理字符
        self.character_threshold = 0.35
        # 初始化词标签对象，用于获取通用标签列表
        wordtag= WordTags(os.path.join(kwargs["model_dir"], "selected_tags.csv"))
        # 获取通用标签列表
        self.general_tags = wordtag.general_tags
        # 将不希望处理的标签转换为集合，方便后续判断
        self.undesired_tags = set(undesired_tags)
        self.caption_separator =", "
        
    def load_model(self, onnx_path):
        print("Running wd14 tagger with onnx")
        print(f"loading onnx model: {onnx_path}")

        if not os.path.exists(onnx_path):
            raise Exception(
                f"onnx model not found: {onnx_path}, please redownload the model with --force_download"
                + " / onnxモデルが見つかりませんでした。--force_downloadで再ダウンロードしてください"
            )
        model = onnx.load(onnx_path)
        self.input_name = model.graph.input[0].name
        try:
            self.batch_size = model.graph.input[0].type.tensor_type.shape.dim[0].dim_value
        except Exception:
            self.batch_size = model.graph.input[0].type.tensor_type.shape.dim[0].dim_param
        del model
        if "OpenVINOExecutionProvider" in ort.get_available_providers():
            # requires provider options for gpu support
            # fp16 causes nonsense outputs
            self.ort_sess = ort.InferenceSession(
                onnx_path,
                providers=(["OpenVINOExecutionProvider"]),
                provider_options=[{'device_type' : "GPU_FP32"}],
            )
        else:
            self.ort_sess = ort.InferenceSession(
                onnx_path,
                providers=(
                    ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else
                    ["ROCMExecutionProvider"] if "ROCMExecutionProvider" in ort.get_available_providers() else
                    ["CPUExecutionProvider"]
                ),
            )
    def preprocess_image(self, image):
        image = load_image_in_cv2(image)
        image = np.array(image)
        image = image[:, :, ::-1]  

        # pad to square
        size = max(image.shape[0:2])
        pad_x = size - image.shape[1]
        pad_y = size - image.shape[0]
        pad_l = pad_x // 2
        pad_t = pad_y // 2
        image = np.pad(image, ((pad_t, pad_y - pad_t), (pad_l, pad_x - pad_l), (0, 0)), mode="constant", constant_values=255)

        interp = cv2.INTER_AREA if size > IMAGE_SIZE else cv2.INTER_LANCZOS4
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)

        image = image.astype(np.float32)
        return image


    def inference(self, bath_imgs):
        imgs = np.array( [self.preprocess_image(img) for img  in bath_imgs])
        probs = self.ort_sess.run(None, {self.input_name: imgs})[0]  # onnx output numpy
        probs = probs[: len(bath_imgs)]

        tag_freq = { }
        images_labels = []
        for _, prob in zip(bath_imgs, probs):
            combined_tags = []
            rating_tag_text = ""
            character_tag_text = ""
            general_tag_text = ""
            # 最初の4つ以降はタグなのでconfidenceがthreshold以上のものを追加する
            # First 4 labels are ratings, the rest are tags: pick any where prediction confidence >= threshold
            for i, p in enumerate(prob[4:]):
                if i < len(self.general_tags) and p >= self.general_threshold:
                    tag_name = self.general_tags[i]
                    if tag_name not in self.undesired_tags:
                        combined_tags.append(tag_name)
            general_tag_text = self.caption_separator.join(combined_tags)
            images_labels.append(general_tag_text)  
        
        return images_labels

if __name__ == "__main__":
    wd14 = WD14Tagger(model_location = "wd14_tagger_model/SmilingWolf_wd-v1-4-swinv2-tagger-v2")
    image = cv2.imread("/Users/mozheng/Documents/工作/workspace/tryon_experiment/images/东亚/好/邦尼邦尼_2/邦尼邦尼_20230412_小红书_4.jpg")
    res = wd14.batch_inference([image])
    print(res)