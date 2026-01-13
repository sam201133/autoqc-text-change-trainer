# 模型总结与集成指南 (Model Summary & Integration Guide)

## 1. 模型概述 (Model Overview)

本模块是一个轻量级的文字变化检测器 (Text Change Detector)，专门设计用于视频流中字幕或固定区域文字的“出现/消失/内容切换”检测。

- **核心原理**: 6 通道差分学习 (6-Channel Difference Learning)。模型同时接收当前帧 (T) 和前一帧 (T-1) 的图像，通过学习两帧之间的空间差异来判定文字状态是否改变。
- **架构**: 深度可分离卷积 (Depthwise Separable Convolutions)，类似于 MobileNetV3 的轻量级架构。
- **输入尺寸**: 256x64 像素 (RGB)。

## 2. 技术参数 (Technical Specifications)

| 参数项                      | 数值                                       |
| :-------------------------- | :----------------------------------------- |
| **总参数量 (Total Params)** | 116,321 (约 0.1M)                          |
| **权重文件大小 (.pth)**     | 约 0.44 MB                                 |
| **输入通道数**              | 6 (3 通道 T-1 帧 + 3 通道 T 帧)            |
| **处理延迟 (CPU)**          | < 5ms (单条 ROI)                           |
| **适用场景**                | 字幕时间轴提取、文字质量检查、动态文字定位 |

## 3. 性能指标 (Performance Metrics)

基于 15 个真实场景视频 (含 SRT 金标准) 的测试结果：

| 指标类型                         | 数值范围 / 均值 | 备注                                     |
| :------------------------------- | :-------------- | :--------------------------------------- |
| **训练集准确率 (Val Acc)**       | **96.88%**      | 10 Epochs 训练后的理论上限               |
| **最佳召回率 (Max Recall)**      | **76%**         | 动态字幕、高对比度特效场景               |
| **中位数召回率 (Median Recall)** | **~40%**        | 各类通用视频场景                         |
| **精准率 (Precision)**           | 10% - 67%       | 对背景剧烈晃动较为敏感，建议配合低通滤波 |

## 4. 集成指南 (Integration Guide)

### 4.1 核心依赖

- PyTorch >= 2.0
- OpenCV-Python
- NumPy

### 4.2 快速使用 (Quick Start)

```python
from src.inference import TimelineGenerator

# 初始化推理引擎
# model_path: .pth 权重文件路径
# roi: None 表示开启 Multi-Strip (多带扫描) 模式，兼容不同位置的字幕
detector = TimelineGenerator(model_path="models/model_v2_6ch.pth", roi=None, device='cpu')

# 执行推理
# 返回 list of (frame_index, probability)
scores = detector.process_video("your_video.mp4")

# 解析得分 (示例阈值 0.15)
change_points = [f for f, p in scores if p > 0.15]
```

### 4.3 空间鲁棒性 (Multi-Strip Mode)

为了兼容不同视频中字幕垂直位置的细微差异，集成时推荐使用 `TimelineGenerator` 的 **Multi-Strip 模式**。该模式会自动扫描底部的三个关键区域并取最大概率值：

- Strip 1: `(0, 750, 1920, 150)`
- Strip 2: `(0, 850, 1920, 150)`
- Strip 3: `(0, 950, 1920, 130)`

## 5. 项目结构参考

- `src/model.py`: 模型结构定义
- `src/inference.py`: 推理与多带扫描逻辑
- `tools/srt_tester.py`: 自动化精度验证工具

---

_本模型作为 Auto QC 系统的初筛模块，建议后续接入 OCR 模块对检测到的“变化点”进行内容识别确认，以达到 100% 的准确度。_
