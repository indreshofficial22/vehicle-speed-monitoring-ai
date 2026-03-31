import cv2
from ultralytics import YOLO

model = YOLO("license_plate_detector.pt")

img = cv2.imread("test.jpg")

results = model(img)

for r in results:
    r.show()