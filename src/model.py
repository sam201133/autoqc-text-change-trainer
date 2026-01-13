import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class TextChangeDetector(nn.Module):
    """
    Lightweight CPU-optimized model for Text Change Detection.
    Architecture:
    - Input: [B, 6, H, W] (Current Frame + Previous Frame stacked)
    - Layers: Stack of Depthwise Separable Convs
    - Head: GAP -> FC -> Sigmoid
    - Params: < 1M constrained
    """
    def __init__(self, input_channels=6):
        super().__init__()
        
        # Initial Conv
        self.conv1 = nn.Conv2d(input_channels, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        # Backbone (MobileNet-like efficient blocks)
        # Stride 2 to downsample quickly
        self.layer1 = DepthwiseSeparableConv(32, 64, 3, stride=2, padding=1)
        self.layer2 = DepthwiseSeparableConv(64, 128, 3, stride=2, padding=1)
        self.layer3 = DepthwiseSeparableConv(128, 256, 3, stride=2, padding=1)
        self.layer4 = DepthwiseSeparableConv(256, 256, 3, stride=1, padding=1) # Keep depth, just refine features
        
        # Classifier Head
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256, 1)

    def forward(self, x):
        # x: [B, 3, H, W]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # GAP
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        
        x = self.dropout(x)
        x = self.fc(x)
        # Inference output logic usually done outside (sigmoid threshold)
        return x # Returns logits

def get_model_params(model):
    return sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    # verification
    model = TextChangeDetector()
    params = get_model_params(model)
    print(f"Model Parameters: {params:,} (Target < 1,000,000)")
    assert params < 1000000, "Model is too heavy!"
    
    dummy_input = torch.randn(1, 6, 64, 256)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
