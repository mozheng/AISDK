import cv2
from tools.swapface import SwapFace


if __name__ == "__main__":
    swapface = SwapFace()
    image = swapface.inference(
        "data/images/斋藤飞鸟.jpg", "data/images/meinv.jpg",
    )
    image = swapface.only_enhance(image)
    cv2.imwrite("swapface_result.jpg", image)