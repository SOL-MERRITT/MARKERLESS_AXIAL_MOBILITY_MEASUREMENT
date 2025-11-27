## Dissertation MMPose Analysis Pipeline

This repository contains a pipeline to:
- Run 2D whole-body pose estimation on participant videos
- Optionally smooth keypoints with a Butterworth low-pass filter
- Compute clinical movement measurements and proxies for the BASMI

### Requirements

Install Python 3.8.2, Then install dependencies:

```bash
pip install -r requirements.txt
```

Notes:
- For CPU-only environments, the listed `torch` and `torchvision` wheels will install CPU builds by default.
- If you have a CUDA GPU, install the matching `torch/torchvision` versions from PyTorch's website, then run `pip install -r requirements.txt` to install the rest.

### Project Structure

- `Input_Participant_Videos/`: Raw `.mp4` videos for MMPose inference
- `Participant_Knee_Ankle_Length.csv`: Partcipants right shank lengths
- `Pose_Estimation_Outputs/`: JSON pose outputs from MMPose
- `Pose_Estimation_Outputs_Smoothed/`: Smoothed pose JSONs
- `Measurements/`: Generated `measurements.csv`
- `batch_inference.py`: Batch inference with MMPose
- `butterworth_filter.py`: Low-pass filters keypoints across time
- `calculate_measures.py`: Computes clinical measurements from pose JSONs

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
Runs MMPose on all `.mp4` videos and writes per‑frame keypoints to JSON.
```bash
python batch_inference.py
```
Output: `Pose_Estimation_Outputs/<video>.json`

### 2) Smooth keypoints (Butterworth low‑pass)
Applies a 4th‑order Butterworth filter (cutoff 6 Hz, sample rate 30 Hz) to x/y keypoint coordinates.
```bash
python butterworth_filter.py
```
Output: `Pose_Estimation_Outputs_Smoothed/<video>.json`

### 3) Calculate measurements
Computes BASMI measures using smoothed keypoints and  scaling from `Participant_Knee_Ankle_Length.csv`.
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

### Troubleshooting

- Ensure your filenaming follows "ParticipantN_Test_ROM_TrialN.mp4".
- No videos processed: ensure `.mp4` files are in `Input_Participant_Videos/`.
- Missing knee–ankle length: add the participant to `Participant_Knee_Ankle_Length.csv`.