import os
import json
import numpy as np
import pandas as pd

KEYPOINTS_MAP = {
    'nose': 0,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16,
    'right_d3_distal_dactylion': 124,
    'left_d3_distal_dactylion': 103,
    'left_ear': 3,
    'right_ear': 4,
    'spine_01': 26,  # L5
    'spine_02': 27,  # L3
    'spine_03': 28,  # T12/L1 (approx L1)
    'spine_04': 29,  # T8
    'spine_05': 30,  # T3
}

NEUTRAL_POSE_FRAMES = 30
MIN_CONFIDENCE_SCORE = 0.5

def parse_filename(filename):
    base_name = os.path.splitext(filename)[0]
    parts = base_name.split('_')
    
    if len(parts) < 3:
        print(f"Error: Could not parse filename '{filename}' - too few parts.")
        return None
    
    if len(parts) == 3:
        return {
            'participant': parts[0],
            'test_type': parts[1],
            'ROM': 'N/A',
            'Trial': parts[2],
        }
    elif len(parts) >= 4:
        trial_part = parts[3]
        if '-' in trial_part:
            trial_part = trial_part.split('-')[0]
        
        return {
            'participant': parts[0],
            'test_type': parts[1],
            'ROM': parts[2],
            'Trial': trial_part,
        }
    else:
        print(f"Error: Could not parse filename '{filename}' - unexpected format.")
        return None


def calculate_scaling_factor(pose_estimations,knee_ankle_length):
    pixel_distances = []
    right_knee_idx = KEYPOINTS_MAP['right_knee']
    right_ankle_idx = KEYPOINTS_MAP['right_ankle']
    keypoint_indices = [right_knee_idx, right_ankle_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                right_knee = keypoints[right_knee_idx]
                right_ankle = keypoints[right_ankle_idx]
                pixel_distance = np.linalg.norm(right_knee[:2] - right_ankle[:2])
                pixel_distances.append(pixel_distance)

    if not pixel_distances:
        print("No valid pixel distances could be calculated.")
        return None

    mean_pixel_distance = np.mean(pixel_distances[:NEUTRAL_POSE_FRAMES])
    if mean_pixel_distance == 0:
        print("Mean pixel distance is 0, cannot calculate scaling factor.")
        return None
    scaling_factor = knee_ankle_length / mean_pixel_distance
    return scaling_factor


def calculate_schober_test(pose_estimations, scaling_factor):
    L5_IDX = KEYPOINTS_MAP.get('spine_01')
    L3_IDX = KEYPOINTS_MAP.get('spine_02')
    L1_IDX = KEYPOINTS_MAP.get('spine_03')

    if any(idx is None for idx in [L5_IDX, L3_IDX, L1_IDX]):
        print("Schober test indices missing. Ensure spine_01/02/03 are defined in KEYPOINTS_MAP.")
        return None

    keypoint_indices = [L1_IDX, L3_IDX, L5_IDX]
    distances_per_frame = []

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                try:
                    if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                        continue
                    l1 = keypoints[L1_IDX][:2]
                    l3 = keypoints[L3_IDX][:2]
                    l5 = keypoints[L5_IDX][:2]
                except (IndexError, ValueError, TypeError):
                    continue

                d_l1_l3 = np.linalg.norm(l1 - l3)
                d_l3_l5 = np.linalg.norm(l3 - l5)
                distances_per_frame.append(d_l1_l3 + d_l3_l5)

    if not distances_per_frame:
        print("No valid Schober distances could be calculated.")
        return None

    neutral_distance = np.mean(distances_per_frame[:NEUTRAL_POSE_FRAMES])
    if neutral_distance == 0:
        print("Neutral Schober distance is 0, cannot calculate delta.")
        return None

    max_distance = max(distances_per_frame)
    delta_distance_pixels = max_distance - neutral_distance
    delta_distance_scaled = delta_distance_pixels * scaling_factor

    return delta_distance_scaled

def all_frontal_flexion(pose_estimations, knee_ankle_length):
    results = []
    scaling_factor = calculate_scaling_factor(pose_estimations, knee_ankle_length)
    if scaling_factor is not None:
        results.append((calculate_schober_test(pose_estimations, scaling_factor), 'SchoberDistance'))
    else:
        results.append((None, 'SchoberDistance'))
    return results

def batch_analysis():
    INPUT_DIR = 'Pose_Estimation_Outputs_Smoothed'
    OUTPUT_DIR = 'Measurements'
    KNEE_ANKLE_CSV = 'Participant_Knee_Ankle_Length.csv'

    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory '{INPUT_DIR}' does not exist.")
        return

    try:
        knee_ankle_length_df = pd.read_csv(KNEE_ANKLE_CSV)
        knee_ankle_length_df['participant_id'] = knee_ankle_length_df['participant_id'].str.strip()
        knee_ankle_length_df['knee_ankle_length'] = knee_ankle_length_df['knee_ankle_length'].astype(str).str.strip().astype(float)
        knee_ankle_dict = dict(zip(knee_ankle_length_df['participant_id'], knee_ankle_length_df['knee_ankle_length']))
        print(f"Loaded knee-ankle length data for {len(knee_ankle_dict)} participants")
        print(f"Participants: {list(knee_ankle_dict.keys())}")
    except FileNotFoundError:
        print(f"Error: Knee-ankle length file '{KNEE_ANKLE_CSV}' not found.")
        return
    except Exception as e:
        print(f"Error: Could not load knee-ankle length data: {e}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    json_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.json')]
    print(f"Found {len(json_files)} JSON files to process.")

    results = []
    processed_count = 0
    error_count = 0

    for json_file in json_files:
        file_info = parse_filename(json_file)
        if not file_info:
            error_count += 1
            continue
            
        print(f"Processing {json_file}...")

        participant_id = file_info['participant']
        if participant_id not in knee_ankle_dict:
            print(f"Error: No knee-ankle length found for participant '{participant_id}'")
            error_count += 1
            continue
        
        knee_ankle_length = knee_ankle_dict[participant_id]

        json_path = os.path.join(INPUT_DIR, json_file)

        try:
            with open(json_path, 'r') as f:
                pose_estimations = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error: Could not read or parse '{json_file}': {e}")
            error_count += 1
            continue
        
        measurement_results = None

        if file_info['test_type'] == 'Schobers':
            measurement_results = all_frontal_flexion(pose_estimations, knee_ankle_length)
        else:
            print(f"Skipping file '{json_file}': only 'Schobers' test type is supported in this build.")
            error_count += 1
            continue
        
        if measurement_results is not None:
            for value, measurement_type in measurement_results:
                if value is not None:
                    results.append({
                        'participant': file_info['participant'],
                        'test_type': file_info['test_type'],
                        'ROM': file_info['ROM'],
                        'trial': file_info['Trial'],
                        'measurement_type': measurement_type,
                        'calculated_value': value
                    })
                    print(f"  {measurement_type}: {value:.2f}")
                else:
                    print(f"  {measurement_type}: Could not calculate")
            processed_count += 1
        else:
            print(f"Could not calculate measurements for '{json_file}'.")
            error_count += 1
            continue
    
    if results:
        df = pd.DataFrame(results)
        output_path = os.path.join(OUTPUT_DIR, 'measurements.csv')
        df.to_csv(output_path, index=False)
        print(f"\nSuccessfully processed {processed_count} files")
        print(f"Results saved to {output_path}")
        print(f"{error_count} files had errors")
        print(f"Total measurements: {len(results)}")
    else:
        print("\nNo results were calculated from any files.")

if __name__ == "__main__":
    batch_analysis()