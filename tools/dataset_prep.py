
import os
import json
import cv2
import numpy as np
import argparse
import xml.etree.ElementTree as ET
from tqdm import tqdm
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare DSText V2 for Fixed-ROI Change Detection")
    parser.add_argument("--input_root", type=str, required=True, help="Root e.g. datasets/DSTextV2")
    parser.add_argument("--output_dir", type=str, required=True, help="Output e.g. datasets/processed")
    parser.add_argument("--padding", type=int, default=10)
    return parser.parse_args()

def get_union_bbox(track_frames, padding):
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')

    for frame in track_frames:
        points = np.array(frame['points'])
        if points.size == 0: continue
        x_coords = points[:, 0]
        y_coords = points[:, 1]
        min_x = min(min_x, np.min(x_coords))
        min_y = min(min_y, np.min(y_coords))
        max_x = max(max_x, np.max(x_coords))
        max_y = max(max_y, np.max(y_coords))

    if min_x == float('inf'): return None

    x = int(max(0, min_x - padding))
    y = int(max(0, min_y - padding))
    w = int(max_x - min_x + 2 * padding)
    h = int(max_y - min_y + 2 * padding)
    return (x, y, w, h)

def parse_xml_annotation(xml_path):
    """
    Parses DSText V2 XML format.
    Returns list of dicts: {'frame_id', 'track_id', 'transcription', 'points'}
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    annotations = []
    
    # Structure: <Frames><frame ID="1"><object ID="1" Transcription="...">...
    for frame_node in root.findall('frame'):
        frame_id = int(frame_node.get('ID'))
        
        for obj_node in frame_node.findall('object'):
            track_id = obj_node.get('ID')
            transcription = obj_node.get('Transcription')
            
            points = []
            for pt in obj_node.findall('Point'):
                points.append([int(pt.get('x')), int(pt.get('y'))])
            
            annotations.append({
                'frame_id': frame_id,
                'track_id': track_id,
                'transcription': transcription,
                'points': points
            })
            
    return annotations


def process_video(video_path, xml_path, output_root, padding):
    annotations = parse_xml_annotation(xml_path)
    if not annotations: return []
    
    # 1. Group by track to calculate Union ROIs
    tracks = {}
    for ann in annotations:
        tid = ann['track_id']
        if tid not in tracks: tracks[tid] = []
        tracks[tid].append(ann)
        
    union_rois = {}
    track_ranges = {}
    track_texts = {} # map track_id -> {frame_id: text}
    
    for tid, track_data in tracks.items():
        if all(x['transcription'] == '##DONT#CARE##' for x in track_data):
            continue
            
        bbox = get_union_bbox(track_data, padding)
        if not bbox: continue
        union_rois[tid] = bbox
        
        frames = [x['frame_id'] for x in track_data]
        track_ranges[tid] = (min(frames), max(frames))
        
        text_map = {}
        for x in track_data:
            text_map[x['frame_id']] = x['transcription']
        track_texts[tid] = text_map

    if not union_rois: return []

    samples = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [Error] Cannot open video {video_path}")
        return []

    # Optimization: Find global min/max frame to avoid reading useless start/end
    global_min = min(r[0] for r in track_ranges.values())
    global_max = max(r[1] for r in track_ranges.values())
    
    # Seek to start
    # ID assumption: XML ID 1 = Frame 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, global_min - 1))
    curr_frame_idx = max(0, global_min - 1)
    
    # Track state for change detection (prev_text)
    # We need to store prev_text per track
    track_prev_text = {tid: None for tid in union_rois}

    while curr_frame_idx < global_max:
        ret, frame = cap.read()
        if not ret: break
        
        fid = curr_frame_idx + 1 # XML ID
        curr_frame_idx += 1
        
        # Check specific range to skip processing? 
        if fid < global_min: continue
        
        img_h, img_w = frame.shape[:2]
        
        # For each track active in this frame
        for tid, (start_f, end_f) in track_ranges.items():
            if start_f <= fid <= end_f:
                # Crop
                ux, uy, uw, uh = union_rois[tid]
                x1, y1 = max(0, ux), max(0, uy)
                x2, y2 = min(img_w, ux+uw), min(img_h, uy+uh)
                
                if x2<=x1 or y2<=y1: continue
                
                roi = frame[y1:y2, x1:x2]
                
                # Save
                rel_path = f"{video_path.stem}/{tid}/{fid}.jpg"
                abs_path = output_root / rel_path
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(abs_path), roi)
                
                # Text Label Logic
                text = track_texts[tid].get(fid)
                if text is None:
                    # Missing annotation for this frame but within range?
                    # Keep previous text or ignore?
                    # Let's ignore label generation for missing frames but keep image?
                    # Or treat as no change?
                    continue

                label = 0
                prev = track_prev_text[tid]
                if prev is not None and text != prev:
                    if text != "##DONT#CARE##" and prev != "##DONT#CARE##":
                        label = 1
                
                track_prev_text[tid] = text
                
                samples.append({
                    "video_id": video_path.name,
                    "track_id": tid,
                    "frame_id": fid,
                    "roi_image": str(rel_path),
                    "label": label,
                    "text": text
                })
                
    cap.release()
    return samples

def find_xml_for_video(video_path, annotations_root):
    # Video: .../train/Category/Video_Name.mp4
    # XML: .../annotations/Category/Video_Name_GT.xml
    
    # 1. Try matching path structure relative to 'train'/'annotations'
    # relative_path = video_path.relative_to(video_path.parents[1]) # e.g. Category/Name.mp4
    # This depends on exact input root.
    
    # Heuristic: Recursive search for Video_Name_GT.xml
    target_name = f"{video_path.stem}_GT.xml"
    
    # Optimization: Look in specific category folder if exists
    category = video_path.parent.name
    candidate = annotations_root / category / target_name
    if candidate.exists():
        return candidate
        
    # Fallback: search all
    results = list(annotations_root.rglob(target_name))
    if results:
        return results[0]
        
    return None

def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    videos_root = input_root / "train"
    annotations_root = input_root / "annotations"
    
    all_video_files = list(videos_root.rglob("*.mp4"))
    print(f"Found {len(all_video_files)} videos in {videos_root}")
    
    all_samples = []
    
    for vid_path in tqdm(all_video_files):
        xml_path = find_xml_for_video(vid_path, annotations_root)
        if not xml_path:
            print(f"Warning: No annotation found for {vid_path.name}")
            continue
            
        s = process_video(vid_path, xml_path, output_dir, args.padding)
        all_samples.extend(s)

    # Split & Save
    unique_vids = list(set(s['video_id'] for s in all_samples))
    import random
    random.shuffle(unique_vids)
    
    n = len(unique_vids)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    
    train_vids = set(unique_vids[:n_train])
    val_vids = set(unique_vids[n_train:n_train+n_val])
    test_vids = set(unique_vids[n_train+n_val:])
    
    train_samples = [s for s in all_samples if s['video_id'] in train_vids]
    val_samples = [s for s in all_samples if s['video_id'] in val_vids]
    test_samples = [s for s in all_samples if s['video_id'] in test_vids]
    
    with open(output_dir / "train.json", 'w') as f: json.dump(train_samples, f, indent=2)
    with open(output_dir / "val.json", 'w') as f: json.dump(val_samples, f, indent=2)
    with open(output_dir / "test.json", 'w') as f: json.dump(test_samples, f, indent=2)
    
    print(f"Done. Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

if __name__ == "__main__":
    main()
