import cv2 as cv
from ultralytics import YOLO

def club_detector(frame, trail_points):

    model = YOLO(r"models_cache\yolov11-golf-club-detection.pt")
    results = model(frame)[0]

    boxes = results.boxes
    names = model.names

    club_head_center = None

    for box in boxes:
        cls = int(box.cls[0])
        label = names[cls]

        if label == "1" or label == 1:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            club_head_center = (cx, cy)

            cv.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        else:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Save trail point
    if club_head_center is not None:
        trail_points.append(club_head_center)

    # Draw trail line
    for i in range(1, len(trail_points)):
        cv.line(frame, trail_points[i-1], trail_points[i], (0,255,255), 3)

    return frame, trail_points