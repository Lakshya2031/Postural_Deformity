# Posture Deformity Detection

## Project Abstract
This project detects knee posture classes (Bowlegs, Knock Knees, Normal Knee) from images or video streams and provides real-time feedback. The system combines a YOLO classifier, a CNN classifier, and a pose-feature model for robust inference on edge devices.

## Project Output (Video)
- Add the demo video link here.

## Project Models Used and Their Training Graphs
- YOLO (Ultralytics) training graphs: project/runs/classify/*/results.png
- CNN (MobileNetV3 Small) training curves: capture from training logs
- Pose-feature model (ExtraTrees): metrics printed during training

## Project Title
Posture Deformity Detection

## Problem Statement
- Detect knee posture class accurately for screening and feedback.
- Reduce misclassification between Bowlegs and Knock Knees.

## Role of Edge Computing
- Jetson Nano runs inference and visualization on-device.
- Low latency and offline capability improve usability in clinics.

## Methodology / Approach
Pipeline: Input -> Preprocessing -> Model -> Output
- Input: webcam or video file
- Preprocessing: resize, normalization, pose feature extraction
- Model: YOLO classifier, CNN classifier, pose-feature model
- Output: label, confidence, inference time, FPS

## Model Details
- YOLO classification model (Ultralytics)
- CNN model: MobileNetV3 Small (PyTorch)
- Pose-feature model: ExtraTrees (scikit-learn)
- Input size: 224x224
- Frameworks: PyTorch, Ultralytics, scikit-learn

## Training Details
- Dataset: project/dataset/kaki-bowlegs-1
- Training procedure: project/basics.ipynb
- Graphs: export results from project/runs/classify

## Results / Output
- Outputs include label, confidence, inference time, FPS
- Add sample screenshots and metrics table here
- Jetson Nano comparison: add latency/FPS numbers

## Setup Instructions (Jetson Nano)
1) Install dependencies
2) Run inference

Commands:
- python main.py
