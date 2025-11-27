import json
import numpy as np
import os
from scipy.signal import butter, filtfilt
from copy import deepcopy

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs  #Nyquist frequency
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0:
        print(f"Warning: Cutoff frequency {cutoff} Hz is too high for sampling rate {fs} Hz. Using 0.95 * Nyquist.")
        normal_cutoff = 0.95
    
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def run_batch_filter():
    RAW_PREDICTIONS_DIR = 'Pose_Estimation_Outputs'
    SMOOTHED_PREDICTIONS_DIR = 'Pose_Estimation_Outputs_Smoothed'
    SAMPLING_RATE = 30  #Hz (frames per second)
    CUTOFF_FREQ = 6  #Hz
    FILTER_ORDER = 4

    if not os.path.exists(RAW_PREDICTIONS_DIR):
        print(f"Error: Raw predictions directory '{RAW_PREDICTIONS_DIR}' not found. Run inference first.")
        return
        
    os.makedirs(SMOOTHED_PREDICTIONS_DIR, exist_ok=True)

    json_files = [f for f in os.listdir(RAW_PREDICTIONS_DIR) if f.endswith('.json')]
    print(f"\nFound {len(json_files)} raw prediction files to filter.")

    for json_file in json_files:
        raw_json_path = os.path.join(RAW_PREDICTIONS_DIR, json_file)
        smoothed_json_path = os.path.join(SMOOTHED_PREDICTIONS_DIR, json_file)

        if os.path.exists(smoothed_json_path):
            print(f"Skipping '{json_file}', smoothed version already exists.")
            continue

        print(f"Filtering '{json_file}'...")
        
        try:
            with open(raw_json_path, 'r') as f:
                frame_data_list = json.load(f)
            
            if not isinstance(frame_data_list, list):
                print(f"  -> Invalid JSON structure in {json_file}. Expected list of frames.")
                continue
            
            keypoints_over_time, scores_over_time = [], []
            valid_frames = []
            
            for i, frame_dict in enumerate(frame_data_list):
                if (isinstance(frame_dict, dict) and 
                    'instances' in frame_dict and 
                    len(frame_dict['instances']) > 0 and
                    'keypoints' in frame_dict['instances'][0]):
                    
                    person_data = frame_dict['instances'][0]
                    keypoints = person_data['keypoints']
                    
                    if (isinstance(keypoints, list) and 
                        len(keypoints) > 0 and 
                        isinstance(keypoints[0], list) and 
                        len(keypoints[0]) >= 2):
                        
                        keypoints_over_time.append(keypoints)
                        if 'keypoint_scores' in person_data:
                            scores_over_time.append(person_data['keypoint_scores'])
                        valid_frames.append(i)
            
            if not keypoints_over_time:
                print(f"No valid keypoints found in {json_file}. Skipping.")
                continue

            keypoints_np = np.array(keypoints_over_time)
            print(f"Processing {keypoints_np.shape[0]} frames with {keypoints_np.shape[1]} keypoints")
            
            num_frames, num_keypoints, num_coords = keypoints_np.shape
            
            smoothed_keypoints = np.copy(keypoints_np)
            
            for keypoint_idx in range(num_keypoints):
                for coord_idx in range(min(num_coords, 2)):
                    try:
                        smoothed_keypoints[:, keypoint_idx, coord_idx] = butter_lowpass_filter(
                            keypoints_np[:, keypoint_idx, coord_idx], 
                            CUTOFF_FREQ, 
                            SAMPLING_RATE, 
                            FILTER_ORDER
                        )
                    except Exception as e:
                        print(f"  -> Warning: Could not filter keypoint {keypoint_idx}, coord {coord_idx}: {e}")
                        smoothed_keypoints[:, keypoint_idx, coord_idx] = keypoints_np[:, keypoint_idx, coord_idx]

            new_frame_data_list = []
            smoothed_idx = 0
            
            for i, frame_dict in enumerate(frame_data_list):
                if i in valid_frames:
                    new_frame_dict = deepcopy(frame_dict)
                    new_frame_dict['instances'][0]['keypoints'] = smoothed_keypoints[smoothed_idx].tolist()
                    new_frame_data_list.append(new_frame_dict)
                    smoothed_idx += 1
                else:
                    new_frame_data_list.append(frame_dict)

            with open(smoothed_json_path, 'w') as f:
                json.dump(new_frame_data_list, f, indent=2)
            
            print(f"Saved smoothed data to '{smoothed_json_path}'")

        except Exception as e:
            print(f"Error filtering '{json_file}': {e}")
            import traceback
            traceback.print_exc()
            
    print("\nBatch filtering complete.")

if __name__ == "__main__":
    run_batch_filter()
