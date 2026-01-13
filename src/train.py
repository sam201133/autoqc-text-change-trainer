import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import argparse
import os
import json
import cv2
from pathlib import Path
from src.model import TextChangeDetector
import time

class TextChangeDataset(Dataset):
    def __init__(self, json_path, transform=None):
        with open(json_path, 'r') as f:
            self.samples = json.load(f)
        self.transform = transform
        self.root = Path(json_path).parent

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            item = self.samples[idx]
            img_path = self.root / item['roi_image']
            label = item['label']
            
            # 1. Load Current Frame
            curr_image = self._load_image(img_path)
            
            # 2. Load Previous Frame
            try:
                p = Path(img_path)
                curr_fid = int(p.stem)
                prev_fid = curr_fid - 1
                prev_path = p.parent / f"{prev_fid}{p.suffix}"
                
                if prev_path.exists():
                    prev_image = self._load_image(prev_path)
                else:
                    prev_image = curr_image.clone() 
            except Exception:
                prev_image = curr_image.clone()
                
            combined = torch.cat([prev_image, curr_image], dim=0)
            return combined, torch.tensor(label, dtype=torch.float32)
            
        except Exception as e:
            # If any error occurs (file missing, etc.), try a random different index
            import random
            return self.__getitem__(random.randint(0, len(self) - 1))

    def _load_image(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
            
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to decode image: {path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (256, 64))
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    train_dataset = TextChangeDataset(args.train_json)
    val_dataset = TextChangeDataset(args.val_json)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Model
    model = TextChangeDetector().to(device)
    
    # Loss & Optimizer
    criterion = nn.BCEWithLogitsLoss() # Use pos_weight if needed
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        start = time.time()
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
            if (i+1) % 100 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Step [{i+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
            
        train_loss /= len(train_dataset)
        
        # Val
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device).unsqueeze(1)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        val_loss /= len(val_dataset)
        acc = correct / total
        
        print(f"Epoch [{epoch+1}/{args.epochs}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {acc:.4f} Time: {time.time()-start:.1f}s")
        
    # Save
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", required=True)
    parser.add_argument("--val_json", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--save_path", default="model.pth")
    args = parser.parse_args()
    
    train(args)
