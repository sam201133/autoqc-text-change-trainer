import cv2
import os

video_path = "Video/ocr_test_001_climate_education.mp4"
roi = (0, 700, 1920, 380) # (x, y, w, h)

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_MSEC, 5000) # Jump to 5 seconds
ret, frame = cap.read()
cap.release()

if ret:
    # Draw ROI rectangle
    x, y, w, h = roi
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
    cv2.putText(frame, "ROI AREA", (x + 10, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    save_path = "f:/_PROJECT ON GOING/Auto QC/02_Project/02_Function_Test/autoqc-text-change-trainer/roi_verification.jpg"
    cv2.imwrite(save_path, frame)
    print(f"Saved ROI verification image to {save_path}")
else:
    print("Failed to read frame")
