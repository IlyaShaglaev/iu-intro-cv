import cv2, numpy as np
from photolab import imread
mask = cv2.cvtColor(imread("out/ball_lamp_mask.png"), cv2.COLOR_BGR2GRAY) > 0
yy, xx = np.mgrid[:640, :960]
gt = (xx - 190) ** 2 + (yy - 560) ** 2 <= 58 ** 2
tp = (mask & gt).sum(); fp = (mask & ~gt).sum(); fn = (~mask & gt).sum()
print("recall", round(tp / (tp + fn), 3), "precision", round(tp / (tp + fp), 3))