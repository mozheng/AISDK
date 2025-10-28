import cv2
from tools.yoloface_det import YOLOFace
from tools.utils.io import plot_boxes_to_image_PIL


if __name__ == "__main__":
    yoloface = YOLOFace()
    image = cv2.imread("data/images/meinv.jpg")
    boxes, kpts, scores = yoloface.inference(image)
    

    labels = []
    for score in scores:
        labels.append(f"face({str(score)[:4]})")
    
    pred_dict = {
            "boxes": boxes,
            "labels": labels,
        }
    
    im, mask = plot_boxes_to_image_PIL(image, pred_dict)
    im.save("yoloface_result.png")