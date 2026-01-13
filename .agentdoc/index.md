# Text Change Detection Module - Agent Docs

**Status: Phase 3 (Training & Tuning)**
**Current Task:** Model Training (Runpod)

This directory contains the documentation and agent context for the CPU-efficient Text Change Detection module.

## Core Documents

- [spec.md](./spec.md): Technical Specification (Architecture, Model, Data, Metrics).
- [workflow/](../.agentdoc/workflow/): Active development workflows.

## Project Root Reference

- [project_plan.md](../project_plan.md): Global development plan and roadmap.

## Module Overview

**Goal:** Detect text changes in a fixed ROI at frame level with high temporal precision using a lightweight CPU model.

**Constraints:**

- Parameters: < 1M
- Inference Time: < 2ms / ROI (CPU)
- Memory: < 20 MB

**Key Components:**

1.  **Frame Sampler**: Selects frames (2-5 fps).
2.  **ROI Cropper**: Extracts fixed regions.
3.  **Detector Model**: Compact CNN.
4.  **Temporal Smoother**: Post-processing for stability.
