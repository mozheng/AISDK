import cv2
from tools.headpose import HeadPose

if __name__ == "__main__":
    image = cv2.imread("data/images/sisters.jpg")
    detector = HeadPose()
    result = detector.inference(image)
    print(result)