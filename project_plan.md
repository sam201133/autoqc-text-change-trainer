# Global Development Plan: Text Change Detector

## Phase 1: Infrastructure & Dataset (Current)

- [x] **Infrastructure Setup**
  - [x] Create project structure (.agentdoc, spec, plan).
  - [x] Set up Docker environment for Runpod.
- [x] **Dataset Engineering (DSText V2)**
  - [x] Download/Access DSText V2.
  - [x] Develop `Pseudo-Fixed ROI` generation tools.
  - [x] Generate Train/Val/Test JSON datasets.

## Phase 2: Model Development (Integration)

- [x] **Architecture Design**
  - [x] Implement candidate models (MobileNetV3-Small minimal, custom Depthwise builds).
  - [x] Profile parameters and FLOPs.
  - [x] Verify < 2ms CPU latency.
- [x] **Training Loop**
  - [x] Implement weighted loss functions.
  - [x] Build training script with metric tracking.
  - [ ] Verify "No Frame Shuffling" data loading.

## Phase 3: Training & Tuning

- [ ] **Runpod execution**
  - [ ] Deploy Docker image.
  - [ ] Execute training runs.
- [ ] **Hyperparameter Tuning**
  - [ ] Tune for Recall vs FP trade-off.
  - [ ] Adjust sequence length context (if using temporal features, though model is frame-based CNN currently).

## Phase 4: Integration & Optimization

- [ ] **Inference Pipeline**
  - [ ] Build `FrameSampler` and `TemporalSmoother`.
  - [ ] Integrate with Model.
- [ ] **Evaluation**
  - [ ] Run full evaluation on Test set.
  - [ ] Measure exact temporal error.
