import torch
import ultralytics
from ultralytics import YOLO
import cv2
import os
import numpy as np

# === Import YOLO custom modules for safe checkpoint loading ===
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.tasks import DetectionModel
from torch.nn.modules.batchnorm import BatchNorm2d
from torch.nn.modules.activation import SiLU
from torch.nn.modules.container import Sequential
from torch.nn.modules.conv import Conv2d

# === Fix for PyTorch 2.6: Safe globals for YOLO checkpoint loading ===
torch.serialization.add_safe_globals([
    C2f,                # Ultralytics custom block
    Conv,               # Ultralytics Conv layer
    DetectionModel,     # YOLO detection model wrapper
    BatchNorm2d,        # Standard BatchNorm
    SiLU,               # SiLU activation
    Sequential,         # nn.Sequential
    Conv2d,             # Standard Conv2d
])

# ===== CONFIG =====
MODEL_PATH = r"F:\smart_sangraha\cjs.pt"   # Your trained YOLO model path
SOURCE_TYPE = "video"                      # "image", "video", or "webcam"
SOURCE_PATH = r"F:\NVR_ch40_main_20250821155704_20250821160019.mp4"               # Path for image or video
# ===================

# --- Load YOLO Model ---
model = YOLO(MODEL_PATH)


# ================== Centroid Tracker ==================
class CentroidTracker:
    def __init__(self, maxDisappeared=50, maxDistance=50):
        self.nextObjectID = 0
        self.objects = dict()
        self.bboxes = dict()
        self.disappeared = dict()
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance

    def register(self, centroid, bbox):
        self.objects[self.nextObjectID] = centroid
        self.bboxes[self.nextObjectID] = bbox
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.bboxes[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    self.deregister(oid)
            return self.objects

        inputCentroids = []
        for (startX, startY, endX, endY) in rects:
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids.append((cX, cY))

        if len(self.objects) == 0:
            for i, c in enumerate(inputCentroids):
                self.register(c, rects[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())
            D = np.zeros((len(objectCentroids), len(inputCentroids)), dtype="float")

            for i in range(len(objectCentroids)):
                for j in range(len(inputCentroids)):
                    D[i, j] = np.linalg.norm(np.array(objectCentroids[i]) - np.array(inputCentroids[j]))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > self.maxDistance:
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.bboxes[objectID] = rects[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            unusedCols = set(range(0, D.shape[1])).difference(usedCols)

            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

            for col in unusedCols:
                self.register(inputCentroids[col], rects[col])

        return self.objects


# ================== Detection Runners ==================
def run_image(path):
    results = model(path)
    for r in results:
        annotated = r.plot()
        cv2.imshow("Image Detection", annotated)
        cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error opening video file: {path}")
        return

    tracker = CentroidTracker(maxDisappeared=40, maxDistance=60)
    countedIDs = set()
    totalCount = 0

    ret, sample = cap.read()
    if not ret:
        print("No frames in video.")
        cap.release()
        return
    frame_h = sample.shape[0]
    line_y = int(frame_h * 0.9)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        person_rects = []
        for r in results:
            if hasattr(r, 'boxes') and r.boxes is not None:
                xyxy = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes, 'xyxy') else np.array([])
                cls = r.boxes.cls.cpu().numpy() if hasattr(r.boxes, 'cls') else np.array([])
                for i in range(len(cls)):
                    if int(cls[i]) == 0:
                        startX, startY, endX, endY = xyxy[i].astype(int)
                        person_rects.append((startX, startY, endX, endY))

        objects = tracker.update(person_rects)

        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (annotated.shape[1], line_y), (0, 0, 255), 2)

        for objectID, centroid in list(tracker.objects.items()):
            cX, cY = centroid
            bbox = tracker.bboxes.get(objectID, None)
            if bbox is not None:
                (sX, sY, eX, eY) = bbox
                cv2.rectangle(annotated, (sX, sY), (eX, eY), (0, 255, 0), 2)
                cv2.putText(annotated, f'ID {objectID}', (sX, sY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if not hasattr(tracker, 'prev_centroids'):
                tracker.prev_centroids = dict()

            prev = tracker.prev_centroids.get(objectID, None)
            if prev is None:
                tracker.prev_centroids[objectID] = cY
            else:
                if prev < line_y and cY >= line_y and objectID not in countedIDs:
                    totalCount += 1
                    countedIDs.add(objectID)
                tracker.prev_centroids[objectID] = cY

        cv2.putText(annotated, f'Counted: {totalCount}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Video Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error accessing the webcam.")
        return

    tracker = CentroidTracker(maxDisappeared=30, maxDistance=60)
    countedIDs = set()
    totalCount = 0

    ret, sample = cap.read()
    if not ret:
        print("No frames from webcam.")
        cap.release()
        return
    frame_h = sample.shape[0]
    line_y = int(frame_h * 0.9)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        person_rects = []
        for r in results:
            if hasattr(r, 'boxes') and r.boxes is not None:
                xyxy = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes, 'xyxy') else np.array([])
                cls = r.boxes.cls.cpu().numpy() if hasattr(r.boxes, 'cls') else np.array([])
                for i in range(len(cls)):
                    if int(cls[i]) == 0:
                        startX, startY, endX, endY = xyxy[i].astype(int)
                        person_rects.append((startX, startY, endX, endY))

        objects = tracker.update(person_rects)

        annotated = frame.copy()
        cv2.line(annotated, (0, line_y), (annotated.shape[1], line_y), (0, 0, 255), 2)

        for objectID, centroid in list(tracker.objects.items()):
            cX, cY = centroid
            bbox = tracker.bboxes.get(objectID, None)
            if bbox is not None:
                (sX, sY, eX, eY) = bbox
                cv2.rectangle(annotated, (sX, sY), (eX, eY), (0, 255, 0), 2)
                cv2.putText(annotated, f'ID {objectID}', (sX, sY - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if not hasattr(tracker, 'prev_centroids'):
                tracker.prev_centroids = dict()

            prev = tracker.prev_centroids.get(objectID, None)
            if prev is None:
                tracker.prev_centroids[objectID] = cY
            else:
                if prev < line_y and cY >= line_y and objectID not in countedIDs:
                    totalCount += 1
                    countedIDs.add(objectID)
                tracker.prev_centroids[objectID] = cY

        cv2.putText(annotated, f'Counted: {totalCount}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Webcam Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ================== Main Runner ==================
if __name__ == "__main__":
    if SOURCE_TYPE == "image":
        run_image(SOURCE_PATH)
    elif SOURCE_TYPE == "video":
        run_video(SOURCE_PATH)
    elif SOURCE_TYPE == "webcam":
        run_webcam()
    else:
        print("Invalid SOURCE_TYPE. Use 'image', 'video', or 'webcam'.")
