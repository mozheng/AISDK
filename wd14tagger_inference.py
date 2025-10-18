import cv2
from tools.wd14tagger import WD14Tagger


if __name__ == "__main__":
    wd14 = WD14Tagger(["open mouth"])   # 不要张嘴标签
    image_1 = cv2.imread("data/images/vansama.jpg")
    image_2 = cv2.imread("data/images/cat_dog.jpg")
    tags = wd14.inference([image_1,image_2])
    for i, tag in enumerate(tags):
        print(f"Image {i+1}:Tags:", tag)