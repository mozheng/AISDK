import os
import requests
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO


def load_image_in_cv2(image):
    """Load an image from file into cv2 a numpy array.
    Args:
      image: a file path (string), or a PIL.Image, or a numpy array
    Returns:
      opencv2 uint8 numpy array with shape (img_height, img_width, 3)
    """
    
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            # 黑白图
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3:
            if image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image
    elif isinstance(image, Image.Image):
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    elif isinstance(image, str):
        if os.path.exists(image):
            return cv2.imread(image)
        else:
            raise ValueError(f"[Error] Image path {image} does not exist.")
    else:
        raise ValueError(f"[Error] Unsupported image type {type(image)}.")

def load_image_in_PIL(image):
    """Load an image from file into a PIL.Image.
    Args:
        image: a file path (string), or a PIL.Image, or a numpy array
    Returns:
        PIL.Image.Image (RGB or L)
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            # 黑白图
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        elif image.ndim == 3:
            if image.shape[2] == 3:
                return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            elif image.shape[2] == 4:
                return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGB))
            else:
                raise ValueError(f"[Error] Unsupported channel number {image.shape[2]} for numpy array.")
        else:
            raise ValueError(f"[Error] Unsupported shape {image.shape} for numpy array.")
    elif isinstance(image, str):
        if os.path.exists(image):
            return Image.open(image).convert("RGB")
        else:
            raise ValueError(f"[Error] Image path {image} does not exist.")
    else:
        raise ValueError(f"[Error] Unsupported image type {type(image)}.")
    

def download_image_in_cv2(url):
    """Download an image from url into cv2 a numpy array.
    Args:
        url: a string, url of the image
    Returns:
        opencv2 uint8 numpy array with shape (img_height, img_width, 3)
    """
    for i in range(3): # 3次重试
        response = requests.get(url)
        image = np.asarray(bytearray(response.content), dtype="uint8")
        return cv2.imdecode(image, cv2.IMREAD_COLOR)


def download_image_in_PIL(url):
    """Download an image from url into a PIL.Image.
    Args:
        url: a string, url of the image
    Returns:
        PIL.Image.Image (RGB)
    """
    for i in range(3): # 3次重试
        response = requests.get(url)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        return image
     

def plot_boxes_to_image_PIL(image, tgt):
    """
    将边界框和标签绘制到图像上
    
    参数:
        image: 图像对象，要绘制边界框的原始图像
        tgt: 包含边界框和标签信息的字典，必须包含以下键：
            - "boxes": 边界框坐标列表
            - "labels": 对应的标签列表
    返回值:
        tuple: (绘制后的图像, 掩码图像)
    """
    boxes = tgt["boxes"]
    labels = tgt["labels"]
    assert len(boxes) == len(labels), "boxes and labels must have same length"

    image_pil = load_image_in_PIL(image)
    draw = ImageDraw.Draw(image_pil)
    mask = Image.new("L", image_pil.size, 0)
    mask_draw = ImageDraw.Draw(mask)

    # draw boxes and masks
    for box, label in zip(boxes, labels):
        color = tuple(np.random.randint(0, 255, size=3).tolist())
        # draw
        x0, y0, x1, y1 = box
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)

        draw.rectangle([x0, y0, x1, y1], outline=color, width=6)
        # draw.text((x0, y0), str(label), fill=color)

        font = ImageFont.load_default()
        if hasattr(font, "getbbox"):
            bbox = draw.textbbox((x0, y0), str(label), font)
        else:
            bbox = draw.textbbox((x0, y0), str(label), font)
        # bbox = draw.textbbox((x0, y0), str(label))
        draw.rectangle(bbox, fill=color)
        draw.text((x0, y0), str(label), fill="white")

        mask_draw.rectangle([x0, y0, x1, y1], fill=255, width=6)

    return image_pil, mask