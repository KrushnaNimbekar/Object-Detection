from ultralytics import YOLO
import cv2
import torch

print("Starting program...")

# ---------------- GPU CHECK ----------------
print("Checking CUDA...")

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

# ---------------- LOAD MODEL ----------------
print("Loading YOLO model...")

model = YOLO("yolov8s.pt")

print("Model loaded successfully")

# ---------------- OPEN CAMERA ----------------
print("Opening camera...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Camera opened successfully")

# ---------------- DETECTION LOOP ----------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # YOLO detection
    results = model(frame, device=0, conf=0.3)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- RELEASE ----------------
cap.release()
cv2.destroyAllWindows()