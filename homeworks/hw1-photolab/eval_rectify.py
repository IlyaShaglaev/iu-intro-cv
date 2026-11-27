import cv2, numpy as np
from photolab import imread
front = cv2.cvtColor(imread("out/front_course.jpg"), cv2.COLOR_BGR2GRAY) < 128
gt    = cv2.cvtColor(imread("../../lectures/L04-geometry/demo/poster-gt.png"), cv2.COLOR_BGR2GRAY) < 128
gt = cv2.resize(gt.astype(np.uint8), (front.shape[1], front.shape[0])) > 0
print("match", round(100 * (front == gt).mean(), 1), "%")