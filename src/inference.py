import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
from src.model import TextChangeDetector

class TimelineGenerator:
    def __init__(self, model_path, roi=None, threshold=0.5, device='cpu'):
        """
        roi: (x, y, w, h) or None (full frame)
        """
        self.device = torch.device(device)
        self.model = TextChangeDetector(input_channels=6) # 6 Channel Model
        
        # Load Weights
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        self.roi = roi
        self.threshold = threshold
        self.prev_frame_tensor = None
        
    def preprocess(self, frame_bgr, strip_roi):
        # Use strip_roi for cropping
        x, y, w, h = strip_roi
        y_max, x_max = frame_bgr.shape[:2]
        crop = frame_bgr[max(0, y):min(y+h, y_max), max(0, x):min(x+w, x_max)]
            
        # Resize to Model Input (256, 64)
        resized = cv2.resize(crop, (256, 64))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize [0, 1] & CHW
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return tensor

    def process_video(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Multi-strip logic: Scan multiple vertical positions to find text
        # If roi is None, scan these 3 typical subtitle locations
        if self.roi:
            strips = [self.roi]
        else:
            # Assuming 1080p, scan 3 strips in the bottom area
            strips = [
                (0, 750, 1920, 150),
                (0, 850, 1920, 150),
                (0, 950, 1920, 130)
            ]
            
        print(f"Processing {video_path.name} | Strips: {len(strips)}")
        
        final_scores = [0.0] * total_frames
        
        for strip_idx, strip_roi in enumerate(strips):
            print(f"  Scanning Strip {strip_idx+1}/{len(strips)}: {strip_roi}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, prev_frame = cap.read()
            if not ret: continue
            
            self.prev_frame_tensor = self.preprocess(prev_frame, strip_roi).to(self.device)
            
            for f_idx in range(1, total_frames):
                ret, frame = cap.read()
                if not ret: break
                
                curr_tensor = self.preprocess(frame, strip_roi).to(self.device)
                input_tensor = torch.cat([self.prev_frame_tensor, curr_tensor], dim=0).unsqueeze(0)
                
                with torch.no_grad():
                    prob = torch.sigmoid(self.model(input_tensor)).item()
                
                # Keep the maximum probability across strips (OR logic)
                if prob > final_scores[f_idx]:
                    final_scores[f_idx] = prob
                
                self.prev_frame_tensor = curr_tensor

        cap.release()
        return [(i, p) for i, p in enumerate(final_scores)]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--roi", help="x,y,w,h (e.g. 0,800,1920,200) for bottom area", default=None)
    args = parser.parse_args()
    
    roi = list(map(int, args.roi.split(','))) if args.roi else None
    
    detector = TimelineGenerator(args.model, roi=roi, device='cuda' if torch.cuda.is_available() else 'cpu')
    scores = detector.process_video(Path(args.video))
    
    # Save scores for analysis
    import json
    with open("inference_scores.json", "w") as f:
        json.dump(scores, f)
    print("Scores saved to inference_scores.json")
