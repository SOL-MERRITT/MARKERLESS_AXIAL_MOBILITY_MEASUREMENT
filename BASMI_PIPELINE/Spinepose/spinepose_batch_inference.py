import os
from spinepose import SpinePoseEstimator
import cv2
import json
import numpy as np

def run_batch_inference():
    INPUT_VIDEO_DIR = 'Input_Participant_Videos'
    ESTIMATION_OUTPUT_DIR = 'Pose_Estimation_Outputs'

    if not os.path.exists(INPUT_VIDEO_DIR):
        os.makedirs(INPUT_VIDEO_DIR, exist_ok=True)
        print(f"Created input directory '{INPUT_VIDEO_DIR}'. Add .mp4 files and re-run if empty.")

    os.makedirs(ESTIMATION_OUTPUT_DIR, exist_ok=True)
    
    print(f"Initializing Inferencer")
    try:
        inferencer = SpinePoseEstimator(device='cpu')
    except Exception as e:
        print(f"Error initialising inferencer: {e}")
        return

    try:
        video_files = [f for f in os.listdir(INPUT_VIDEO_DIR) if f.endswith('.mp4')]
        print(f"Found {len(video_files)} videos to process.")
    except Exception as e:
        print(f"Error reading input directory: {e}")
        return

    if not video_files:
        print("No .mp4 files found in the input directory.")
        return

    for video_filename in video_files:
        input_video_path = os.path.join(INPUT_VIDEO_DIR, video_filename)
        output_json_filename = video_filename.replace('.mp4', '.json')
        output_json_path = os.path.join(ESTIMATION_OUTPUT_DIR, output_json_filename)

        if os.path.exists(output_json_path):
            print(f"Skipping '{video_filename}', estimation already exists.")
            continue
        
        print(f"Processing '{video_filename}'...")
        try:
            video = cv2.VideoCapture(input_video_path)
            if not video.isOpened():
                print(f"Error: Could not open video '{video_filename}'")
                continue
            
            frame_data_list = []
            frame_count = 0
            
            while True:
                ret, frame = video.read()
                if not ret:
                    break
                
                keypoints, scores = inferencer(frame)
                
                frame_data = {
                    'instances': []
                }
                
                for i in range(len(keypoints)):
                    kpts_with_score = []
                    for j in range(len(keypoints[i])):
                        x, y = keypoints[i][j]
                        score = scores[i][j]
                        kpts_with_score.append([float(x), float(y), float(score)])
                    
                    instance = {
                        'keypoints': kpts_with_score,
                        'keypoint_scores': scores[i].tolist(),
                        'bbox': [0, 0, frame.shape[1], frame.shape[0]]
                    }
                    frame_data['instances'].append(instance)
                
                frame_data_list.append(frame_data)
                frame_count += 1
            
            video.release()
            
            with open(output_json_path, 'w') as f:
                json.dump(frame_data_list, f, indent=2)
            
            print(f"Saved estimation to '{output_json_path}' ({frame_count} frames)")
                
        except Exception as e:
            print(f"Error processing '{video_filename}': {e}")
            continue
        
    print("\nBatch inference complete.")

if __name__ == "__main__":
    run_batch_inference()
