import cv2
import numpy as np
import time

print("Ładowanie modelu AI...")

net = cv2.dnn.readNetFromTensorflow('models/ssd_mobilenet_v3/frozen_inference_graph.pb',
                                   'models/ssd_mobilenet_v3/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt')

try:
    net = cv2.dnn.readNetFromTensorflow('models/ssd_mobilenet_v3/frozen_inference_graph.pb',
                                         'models/ssd_mobilenet_v3/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt')
    print("Załadowano model MobileNet SSD")
except:
    print("Używam prostszego detektora...")
    net = None

classes = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

target_classes = ['bird', 'airplane', 'kite', 'cell phone']

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Błąd: Nie można otworzyć kamery!")
    exit()

print("🎯 Kamera gotowa!")
print("⏹️  Naciśnij 'Q' aby wyjść")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Błąd odczytu klatki!")
            break
        
        objects_detected = 0
        
        if net is not None:
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [127.5, 127.5, 127.5])
            net.setInput(blob)
            
            start_time = time.time()
            outputs = net.forward()
            end_time = time.time()
            
            height, width = frame.shape[:2]
            
            for detection in outputs[0, 0]:
                confidence = detection[2]
                class_id = int(detection[1])
                
                if confidence > 0.5 and class_id < len(classes) and classes[class_id] in target_classes:
                    objects_detected += 1
                    
                    x = int(detection[3] * width)
                    y = int(detection[4] * height)
                    w = int(detection[5] * width) - x
                    h = int(detection[6] * height) - y
                    
                    if classes[class_id] == 'bird':
                        color = (0, 255, 255)
                        label = "PTAK"
                    elif classes[class_id] == 'airplane':
                        color = (255, 0, 0)
                        label = "SAMOLOT"
                    elif classes[class_id] == 'kite':
                        color = (255, 0, 255)
                        label = "LATAWIEC"
                    else:
                        color = (0, 255, 0)
                        label = classes[class_id].upper()
                    
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    
                    label_text = f"{label}: {confidence:.2f}"
                    cv2.putText(frame, label_text, (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    center_x = x + w//2
                    center_y = y + h//2
                    cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            
            edges = cv2.Canny(blurred, 50, 150)
            
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if 500 < area < 5000:
                    objects_detected += 1
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, "OBIEKT", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if net is not None:
            fps = 1 / (end_time - start_time) if (end_time - start_time) > 0 else 0
            cv2.putText(frame, f'AI FPS: {fps:.1f}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, f'Obiekty: {objects_detected}', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if objects_detected > 0:
            cv2.putText(frame, 'WYKRYTO OBIEKT!', (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('AI Detektor - Nacisnij Q', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("Zamykanie...")
            break
            
finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Program zamknięty!")