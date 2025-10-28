import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .repo.grounding_dino.groundingdino.datasets import transforms as T
from .repo.grounding_dino.groundingdino.models import build_model
from .repo.grounding_dino.groundingdino.util import box_ops
from .repo.grounding_dino.groundingdino.util.slconfig import SLConfig
from .repo.grounding_dino.groundingdino.util.utils import (
    clean_state_dict,
    get_phrases_from_posmap,
)
from .repo.grounding_dino.groundingdino.util.vl_utils import (
    create_positive_map_from_span,
)

from .utils.io import load_image_in_PIL

class GroundingDINOImagePredictor:
    def __init__(self, **kwargs):
        
        if "model_dir" not in kwargs: 
            kwargs["model_dir"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", "grounding_dino")
        if "config_dir" not in kwargs:
            kwargs["config_dir"] = os.path.join(os.path.dirname(__file__), "repo", "grounding_dino", "groundingdino", "config")
        if "model_name" not in kwargs:
            kwargs["model_name"] = "GroundingDINO_SwinT_OGC"
        if "device" not in kwargs:
            kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        
        self._device = kwargs["device"]
        self.config_file = os.path.join(kwargs["config_dir"], f"{kwargs['model_name']}.py")
        self.checkpoint_path = os.path.join(kwargs["model_dir"], f"{kwargs['model_name']}.pth")
            
        self.model = self.load_model(self.config_file, self.checkpoint_path)

    def load_model(self, model_config_path, model_checkpoint_path):
        self.args = SLConfig.fromfile(model_config_path)
        self.args.device = self._device
        model = build_model(self.args)
        checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
        load_res = model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        print(load_res)
        _ = model.eval()
        return model
    
    def prepare_image(self, image_pil):
        transform = T.Compose(
            transforms=[
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        image, _ = transform(image_pil, None)  # 3, h, w
        return image_pil, image

    def inference(self, image, 
                text_prompt: str,
                box_threshold=0.3,
                text_threshold=0.25,
                token_spans=None,
                **args):
        '''
        use GroundingDINO model to detect objects in an image.
        parameters:
            image: PIL.Image
            text_prompt: The text prompt to be detected. 
            box_threshold: The box threshold to filter the bounding boxes.
            text_threshold: The text threshold to filter the phrases.
            token_spans: The positions of start and end positions of phrases of interest. \
                     For example, a caption is 'a cat and a dog', \
                     if you would like to detect 'cat', the token_spans should be '[[[2, 5]], ]', since 'a cat and a dog'[2:5] is 'cat'. \
                     if you would like to detect 'a cat', the token_spans should be '[[[0, 1], [2, 5]], ]', since 'a cat and a dog'[0:1] is 'a', and 'a cat and a dog'[2:5] is 'cat'. \
            **args: other parameters
        Return:
            pred_dict: A dict containing the detection results, with two keys:
                  - 'boxes': The list of bounding boxes detected, in the format of [x0, y0, x1, y1]
                  - 'labels': The list of predicted labels corresponding to the boxes
        使用GroundingDINO模型根据文本提示在图像中检测目标物体
        参数:
            image: 输入图像，可以是PIL.Image对象或其他图像格式
            text_prompt: 用于检测的文本提示，描述要检测的物体
            box_threshold: 边界框置信度阈值，用于过滤低置信度的边界框（默认值0.3）
            text_threshold: 文本置信度阈值，用于过滤低置信度的短语（默认值0.25）
            token_spans: 文本中感兴趣短语的起始和结束位置。
                    例如，对于描述'a cat and a dog'，
                    如果只想检测'cat'，则token_spans应为'[[[2, 5]], ]'，因为'a cat and a dog'[2:5]是'cat'
                    如果想检测'a cat'，则token_spans应为'[[[0, 1], [2, 5]], ]'，因为'a cat and a dog'[0:1]是'a'，'a cat and a dog'[2:5]是'cat'
            **args: 其他可选参数
    
        返回:
            pred_dict: 包含检测结果的字典，包含两个键：
                  - 'boxes': 检测到的边界框坐标列表，格式为[x0, y0, x1, y1]
                  - 'labels': 对应的预测标签列表             
        '''
        
        image = load_image_in_PIL(image)
        image_pil, image = self.prepare_image(image)
        
        if token_spans is not None:
            text_threshold = None
            print("Using token_spans. Set the text_threshold to None.")
        
        boxes_filt, pred_phrases, scores = self._predict(image, 
                                                 text_prompt, 
                                                 box_threshold, 
                                                 text_threshold, 
                                                 token_spans=eval(f"{token_spans}"))

        H, W = image_pil.size[1], image_pil.size[0]
        boxes = []
        for box in boxes_filt:
            # from 0..1 to 0..W, 0..H
            box = box * torch.Tensor([W, H, W, H])
            # from xywh to xyxy
            box[:2] -= box[2:] / 2
            box[2:] += box[:2]
            # random color
            color = tuple(np.random.randint(0, 255, size=3).tolist())
            # draw
            x0, y0, x1, y1 = box
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            boxes.append([x0, y0, x1, y1])
        
        return boxes, pred_phrases, scores
    
    def _predict(self, image, text_prompt, box_threshold, text_threshold=None, with_logits=False, token_spans=None):
        assert text_threshold is not None or token_spans is not None, "text_threshould and token_spans should not be None at the same time!"
        caption = text_prompt.lower()
        caption = caption.strip()
        if not caption.endswith("."):
            caption = caption + "."
        device = self.args.device
        self.model = self.model.to(device)
        image = image.to(device)
        with torch.no_grad():
            outputs = self.model(image[None], captions=[caption])
        logits = outputs["pred_logits"].sigmoid()[0]  # (nq, 256)
        boxes = outputs["pred_boxes"][0]  # (nq, 4)
        scores = []
        # filter output
        if token_spans is None:
            logits_filt = logits.cpu().clone()
            boxes_filt = boxes.cpu().clone()
            filt_mask = logits_filt.max(dim=1)[0] > box_threshold
            logits_filt = logits_filt[filt_mask]  # num_filt, 256
            boxes_filt = boxes_filt[filt_mask]  # num_filt, 4

            # get phrase
            tokenlizer = self.model.tokenizer
            tokenized = tokenlizer(caption)
            # build pred
            pred_phrases = []
            for logit, box in zip(logits_filt, boxes_filt):
                pred_phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenlizer)
                scores.append(logit.max().item())
                if with_logits:
                    pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")
                else:
                    pred_phrases.append(pred_phrase)
        else:
            # given-phrase mode
            positive_maps = create_positive_map_from_span(
            self.model.tokenizer(text_prompt),
            token_span=token_spans
            ).to(image.device) # n_phrase, 256

            logits_for_phrases = positive_maps @ logits.T # n_phrase, nq
            all_logits = []
            all_phrases = []
            all_boxes = []
            for (token_span, logit_phr) in zip(token_spans, logits_for_phrases):
                # get phrase
                phrase = ' '.join([caption[_s:_e] for (_s, _e) in token_span])
                # get mask
                filt_mask = logit_phr > box_threshold
                # filt box
                all_boxes.append(boxes[filt_mask])
                # filt logits
                all_logits.append(logit_phr[filt_mask])
                if with_logits:
                    logit_phr_num = logit_phr[filt_mask]
                    all_phrases.extend([phrase + f"({str(logit.item())[:4]})" for logit in logit_phr_num])
                else:
                    all_phrases.extend([phrase for _ in range(len(filt_mask))])
            boxes_filt = torch.cat(all_boxes, dim=0).cpu()
            pred_phrases = all_phrases
        return boxes_filt, pred_phrases, scores
