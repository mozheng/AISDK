import cv2
import numpy as np
from tools.sam2image_seg import SAM2ImagePredictor
from tools.utils.io import load_image_in_PIL

if __name__ == "__main__":
    
    
    predictor = SAM2ImagePredictor()
    image_pil = load_image_in_PIL("data/images/cat_dog.jpg")
    
    # # 单点预测分割法，输入点坐标和点标签，输出mask、iou、low_res_mask
    # # 点标签：1表示前景点，0表示背景点
    # all_masks, all_ious, _ = predictor.predict(image_pil, 
    #                                            point_coords_batch=[np.array([[500, 500]])], 
    #                                            point_labels_batch=[np.array([1])])
    
    # 框选预测分割法，输入框坐标，输出mask、iou、low_res_mask
    all_masks, all_ious, _ = predictor.inference(image_pil, 
                                               box_batch=[np.array([369, 303, 638, 722])],)

    # mask 为[0, 1]的浮点数值，经show_mask处理后变成RGBA格式的图像
    # iou 可以看成score，越接近1越准确，如果有流程自动化要求，可以选iou数字最大的mask
    for masks,ious in zip(all_masks, all_ious):
        print("Mask shape:", masks.shape)
        print("IoUs:", ious)
        for index, (mask, iou) in enumerate(zip(masks, ious)):
            # mask_image 是RGBA格式的图像
            mask_image = predictor.show_mask(mask, random_color=True, borders=True)
            cv2.imwrite("mask_{}.png".format(index), mask_image)

