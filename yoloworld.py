import cv2
from ultralytics import YOLOWorld
from collections import Counter

model = YOLOWorld('yolov8x-worldv2.pt')
model.set_classes(['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'ambulance', 'police car', 'van', 'auto rickshaw'])

results = model('trafficam2.jpeg', conf=0.1, imgsz=1280)
names = model.names
classes = [names[int(c)] for r in results for c in r.boxes.cls]
counts = Counter(classes)

print('=== VEHICLE COUNT ===')
for k,v in counts.items(): print(f'  {k}: {v}')
print(f'  TOTAL: {len(classes)}')

annotated = results[0].plot()
cv2.putText(annotated, f'Total: {len(classes)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
cv2.imshow('YOLO-World Detection', annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()