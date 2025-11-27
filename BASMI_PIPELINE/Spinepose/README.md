## Dissertation Spinepose Analysis Pipeline

This repository contains a pipeline to:
- Run 2D whole-body pose estimation on participant videos
- Optionally smooth keypoints with a Butterworth low-pass filter
- Compute clinical modified Schober's test measurement.

### Requirements

Install Python 3.13.2, Then install dependencies:

```bash
pip install -r requirements.txt
```

### Project Sructure

- `Input_Participant_Videos/`: videos for Spinepose inference
- `Participant_Knee_Ankle_Length.csv`: knee–ankle lengths used to scale pixel distances
- `Pose_Estimation_Outputs/`: raw pose estimation JSON output
- `Pose_Estimation_Outputs_Smoothed/`: filtered JSON output
- `Measurements/`: Generated `measurements.csv`

### Data Preparation

1) Place your participant videos in one of:
   - `Input_Participant_Videos/`

2) Create a CSV named `Participant_Knee_Ankle_Length.csv` in the repository root folder:

```csv
participant_id,knee_ankle_length
Participant1,45
Participant2,47
```
Values are in centimeters. This is used to scale pixel distances.

### Running the Pipeline

### 1) Batch pose inference
Runs SpinePose on all `.mp4` videos and writes per‑frame keypoints to JSON.
```bash
python spinepose_batch_inference.py
```
Output: `Pose_Estimation_Outputs/<video>.json`

### 2) Smooth keypoints (Butterworth low‑pass)
Applies a 4th‑order Butterworth filter (cutoff 6 Hz, sample rate 30 Hz) to x/y keypoint coordinates.
```bash
python butterworth_filter.py
```
Output: `Pose_Estimation_Outputs_Smoothed/<video>.json`

### 3) Calculate measurements
Computes Schober distance delta using smoothed keypoints and participant‑specific scaling from `Participant_Knee_Ankle_Length.csv`.
```bash
python calculate_measures.py
```
Output: `Measurements/measurements.csv`

## Inputs and assumptions
- Filtering assumes 30 FPS videos (adjust in `butterworth_filter.py` if needed).

### Key Configuration Points

- Confidence threshold: defined as `MIN_CONFIDENCE_SCORE` in `calculate_measures.py`.
- Neutral pose frame count: `NEUTRAL_POSE_FRAMES` in `calculate_measures.py`.
- Butterworth filter params: `SAMPLING_RATE`, `CUTOFF_FREQ`, `FILTER_ORDER` in `butterworth_filter.py`.

## Troubleshooting
- Ensure your filenaming follows "ParticipantN_Test_ROM_TrialN.mp4".
- No videos processed: ensure `.mp4` files are in `Input_Participant_Videos/`.
- Missing knee–ankle length: add the participant to `Participant_Knee_Ankle_Length.csv`.

