import cv2
from ultralytics import YOLO
from collections import Counter
import sys
import os

# ── Parse source from command line ───────────────────────────────────────────
source = None
for arg in sys.argv[1:]:
    if arg.startswith('source='):
        source = arg.split('=', 1)[1].strip('"').strip("'")

if not source:
    print("Usage: python count.py source=yourfile.jpg  OR  source=yourvideo.mp4")
    sys.exit(1)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model = YOLO('yolov8x.pt')
vehicle_classes = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
ext = os.path.splitext(source)[1].lower()
is_image = ext in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE MODE
# ─────────────────────────────────────────────────────────────────────────────
if is_image:
    results = model(source, conf=0.15, imgsz=1280)
    names = model.names
    classes = [names[int(c)] for r in results for c in r.boxes.cls
               if names[int(c)] in vehicle_classes]
    counts = Counter(classes)
    total = len(classes)

    print('\n=== VEHICLE COUNT ===')
    for k, v in counts.items():
        print(f'  {k}: {v}')
    print(f'  TOTAL: {total}')

    annotated = results[0].plot()
    cv2.putText(annotated, f'Total Vehicles: {total}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imshow('Vehicle Count', annotated)
    print('Press any key to close...')
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ─────────────────────────────────────────────────────────────────────────────
# VIDEO MODE
# ─────────────────────────────────────────────────────────────────────────────
else:
    results_gen = model(source, conf=0.2, imgsz=640, stream=True)
    names = model.names
    frame_num = 0

    for result in results_gen:
        frame_num += 1
        classes = [names[int(c)] for c in result.boxes.cls
                   if names[int(c)] in vehicle_classes]
        total = len(classes)
        counts = Counter(classes)

        annotated = result.plot()
        cv2.putText(annotated, f'Vehicles: {total}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow('Vehicle Count', annotated)
        print(f'Frame {frame_num}: {total} vehicles - {dict(counts)}')

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print('Stopped by user.')
            break

    cv2.destroyAllWindows()
