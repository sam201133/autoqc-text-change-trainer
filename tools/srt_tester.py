import re
import os
import cv2
import json
import torch
import numpy as np
from datetime import timedelta
from pathlib import Path
from src.inference import TimelineGenerator

def parse_srt_time(time_str):
    hours, minutes, seconds = time_str.replace(',', '.').split(':')
    td = timedelta(hours=int(hours), minutes=int(minutes), seconds=float(seconds))
    return td.total_seconds()

def get_srt_events(srt_path, fps):
    """Returns a set of frame indices where a subtitle appears or disappears."""
    if not os.path.exists(srt_path):
        return set()
    
    with open(srt_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    pattern = re.compile(r'(\d{2}:\d{2}:\d{2}[,\.]\d{3}) --> (\d{2}:\d{2}:\d{2}[,\.]\d{3})')
    matches = pattern.findall(content)
    
    events = set()
    for start_time, end_time in matches:
        start_frame = int(parse_srt_time(start_time) * fps)
        end_frame = int(parse_srt_time(end_time) * fps)
        events.add(start_frame)
        events.add(end_frame)
    return events

def validate_video(video_path, srt_path, model_path, roi, threshold=0.15):
    detector = TimelineGenerator(model_path, roi=roi, device='cuda' if torch.cuda.is_available() else 'cpu')
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    gt_events = get_srt_events(srt_path, fps)
    print(f"Video: {video_path.name} | FPS: {fps:.2f} | GT Events: {len(gt_events)}")
    
    # Run Inference
    scores = detector.process_video(video_path)
    
    # Evaluation Logic
    precision_recall_window = int(fps * 0.5) # 0.5s tolerance
    
    hits = 0
    false_positives = 0
    detected_events = [f for f, p in scores if p > threshold]
    
    # Debug: show top 5 scores
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"Top scores: {[f'{f}: {p:.2f}' for f, p in sorted_scores[:5]]}")
    
    matched_gt = set()
    for df in detected_events:
        found = False
        for gf in gt_events:
            if abs(df - gf) <= precision_recall_window:
                hits += 1
                matched_gt.add(gf)
                found = True
                break
        if not found:
            false_positives += 1
            
    recall = len(matched_gt) / len(gt_events) if gt_events else 1.0
    precision = hits / len(detected_events) if detected_events else 1.0
    
    return {
        "video": video_path.name,
        "recall": recall,
        "precision": precision,
        "hits": hits,
        "gt_count": len(gt_events),
        "fp": false_positives
    }

def main():
    video_dir = Path("Video")
    model_path = Path("models/model_v2_6ch.pth")
    # Using None to trigger multi-strip logic in TimelineGenerator
    default_roi = None 
    threshold = 0.15
    
    results = []
    videos = list(video_dir.glob("*.mp4"))
    
    for v_path in videos:
        srt_path = v_path.with_suffix(".srt")
        if not srt_path.exists():
            continue
            
        print(f"\n--- Testing {v_path.name} ---")
        try:
            res = validate_video(v_path, srt_path, model_path, default_roi, threshold)
            results.append(res)
            print(f"Result: Recall={res['recall']:.2f}, Precision={res['precision']:.2f}")
        except Exception as e:
            print(f"Error testing {v_path.name}: {e}")
            
    print("\n" + "="*30)
    print("FINAL VALIDATION SUMMARY")
    print("="*30)
    for r in results:
        print(f"{r['video']:40} | Recall: {r['recall']:.2f} | Precision: {r['precision']:.2f}")

if __name__ == "__main__":
    main()
