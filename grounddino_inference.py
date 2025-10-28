# 现在，比grounddino效果更好的模型也有。比如florence2，请酌情选择

from tools.groundingdino_det import GroundingDINOImagePredictor
from tools.utils.io import load_image_in_PIL, plot_boxes_to_image_PIL


if __name__ == "__main__":
    predictor = GroundingDINOImagePredictor()
    image_pil = load_image_in_PIL("data/images/cat_dog.jpg")
    boxes, pred_phrases, scores = predictor.inference(image=image_pil, text_prompt="a cat")

    labels = []
    for pre_phrase,score in zip(pred_phrases,scores):
        labels.append(f"{pre_phrase}({str(score)[:4]})")
    
    pred_dict = {
            "boxes": boxes,
            "labels": labels,
        }
    im, mask = plot_boxes_to_image_PIL(image_pil, pred_dict)
    im.save("result.png")    
    