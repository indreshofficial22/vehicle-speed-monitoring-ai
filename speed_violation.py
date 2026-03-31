import cv2
import math
import os
import time
import re
import simpleaudio as sa
import easyocr
from ultralytics import YOLO

# ---------------- CONFIG ----------------

VIDEO_PATH = "traffic.mp4"
ALARM_SOUND = "alarm.wav"
SAVE_DIR = "overspeed_captures"

SPEED_LIMIT = 60
METERS_PER_PIXEL = 0.05

FRAME_RESIZE = 0.75
PLATE_CONF_THRESHOLD = 0.30
ALARM_COOLDOWN = 5

# ---------------- INITIALIZE ----------------

os.makedirs(SAVE_DIR, exist_ok=True)

vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO("license_plate_detector.pt")

reader = easyocr.Reader(['en'])

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)

wave_obj = sa.WaveObject.from_wave_file(ALARM_SOUND)

prev_positions = {}
speed_history = {}
captured_ids = set()

last_alarm_time = 0


# ---------------- UTILITIES ----------------

def clean_plate(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return text


def play_alarm():
    global last_alarm_time
    current = time.time()

    if current - last_alarm_time > ALARM_COOLDOWN:
        wave_obj.play()
        last_alarm_time = current


def compute_speed(track_id, cx, cy):

    if track_id not in prev_positions:
        prev_positions[track_id] = (cx, cy)
        return 0

    px, py = prev_positions[track_id]

    displacement = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)

    speed = displacement * fps * METERS_PER_PIXEL * 3.6

    prev_positions[track_id] = (cx, cy)

    if track_id not in speed_history:
        speed_history[track_id] = []

    speed_history[track_id].append(speed)

    if len(speed_history[track_id]) > 5:
        speed_history[track_id].pop(0)

    return sum(speed_history[track_id]) / len(speed_history[track_id])


def detect_plate(vehicle_crop):

    plate_number = "UNKNOWN"

    if vehicle_crop.size == 0:
        return plate_number

    results = plate_model(vehicle_crop)[0]

    for plate in results.boxes.data.tolist():

        x1, y1, x2, y2, conf, cls = plate

        if conf < PLATE_CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        plate_crop = vehicle_crop[y1:y2, x1:x2]

        if plate_crop.size == 0:
            continue

        # Improve OCR accuracy
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

        gray = cv2.bilateralFilter(gray, 11, 17, 17)

        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        ocr_results = reader.readtext(thresh)

        if len(ocr_results) > 0:
            plate_number = clean_plate(ocr_results[0][-2])
            break

    return plate_number


# ---------------- MAIN LOOP ----------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, None, fx=FRAME_RESIZE, fy=FRAME_RESIZE)

    results = vehicle_model.track(
        frame,
        persist=True,
        conf=0.3,
        classes=[2,3,5,7],  # car, motorcycle, bus, truck
        verbose=False
    )

    if results[0].boxes.id is None:
        cv2.imshow("Speed Violation Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        continue

    boxes = results[0].boxes.xyxy.cpu().numpy()
    ids = results[0].boxes.id.cpu().numpy()

    for box, track_id in zip(boxes, ids):

        x1, y1, x2, y2 = map(int, box)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        speed = compute_speed(track_id, cx, cy)

        label = f"ID {int(track_id)} {speed:.1f} km/h"

        color = (0,255,0)

        if speed > SPEED_LIMIT:

            color = (0,0,255)
            label += " OVER"

            play_alarm()

            if track_id not in captured_ids:

                vehicle_crop = frame[y1:y2, x1:x2]

                plate_number = detect_plate(vehicle_crop)

                timestamp = time.strftime("%Y%m%d_%H%M%S")

                filename = f"{plate_number}_{int(speed)}kmh_{timestamp}.jpg"

                save_path = os.path.join(SAVE_DIR, filename)

                cv2.imwrite(save_path, vehicle_crop)

                print(f"Overspeed Vehicle | Plate: {plate_number} | Speed: {speed:.1f}")

                captured_ids.add(track_id)

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

        cv2.putText(
            frame,
            label,
            (x1,y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imshow("Speed Violation Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


# ---------------- CLEANUP ----------------

cap.release()
cv2.destroyAllWindows()