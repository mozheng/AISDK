import cv2
from tools.dwpose import DWposeDetector


if __name__ == "__main__":
    detector = DWposeDetector()
    image = cv2.imread("data/images/vansama.jpg")
    pose = detector.inference(image)
    
    img = detector.draw_pose(pose, image.shape[0], image.shape[1])
    cv2.imwrite("dwpose_result.jpg", img)