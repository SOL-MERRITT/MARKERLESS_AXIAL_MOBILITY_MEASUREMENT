import os
import math
import json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

#COCO wholebody keypoints map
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
                pixel_distance = np.linalg.norm(right_knee - right_ankle)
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

def calculate_lateral_flexion_trunk_inclination(pose_estimations):
    angles_per_frame = []
    ls_idx = KEYPOINTS_MAP['left_shoulder']
    rs_idx = KEYPOINTS_MAP['right_shoulder']
    lh_idx = KEYPOINTS_MAP['left_hip']
    rh_idx = KEYPOINTS_MAP['right_hip']
    keypoint_indices = [ls_idx, rs_idx, lh_idx, rh_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                try:
                    shoulder_midpoint = (keypoints[ls_idx] + keypoints[rs_idx]) / 2
                    hip_midpoint = (keypoints[lh_idx] + keypoints[rh_idx]) / 2
                    trunk_vec = shoulder_midpoint - hip_midpoint
                    vert_vec = np.array([0, -1])
                    angle_rad = math.atan2(np.linalg.det([trunk_vec, vert_vec]), np.dot(trunk_vec, vert_vec))
                    angles_per_frame.append(math.degrees(angle_rad))
                except (IndexError, ValueError):
                    continue

    if not angles_per_frame:
        print("No valid angles could be calculated.")
        return None

    initial_angle = np.mean(angles_per_frame[:NEUTRAL_POSE_FRAMES])
    right_rom = max(angles_per_frame) - initial_angle
    left_rom = initial_angle - min(angles_per_frame)
    average_rom = (right_rom + left_rom) / 2

    return average_rom

def calculate_lateral_flexion_finger_to_ankle(pose_estimations,scaling_factor):
    right_pixel_distances_per_frame = []
    left_pixel_distances_per_frame = []
    right_d3_distal_dactylion_idx = KEYPOINTS_MAP['right_d3_distal_dactylion']
    right_ankle_idx = KEYPOINTS_MAP['right_ankle']
    left_d3_distal_dactylion_idx = KEYPOINTS_MAP['left_d3_distal_dactylion']
    left_ankle_idx = KEYPOINTS_MAP['left_ankle']
    keypoint_indices = [right_d3_distal_dactylion_idx, right_ankle_idx, left_d3_distal_dactylion_idx, left_ankle_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                right_d3_distal_dactylion = keypoints[right_d3_distal_dactylion_idx]
                right_ankle = keypoints[right_ankle_idx]
                left_d3_distal_dactylion = keypoints[left_d3_distal_dactylion_idx]
                left_ankle = keypoints[left_ankle_idx]
                right_vertical_distance = abs(right_d3_distal_dactylion[1] - right_ankle[1])
                right_pixel_distances_per_frame.append(right_vertical_distance)
                left_vertical_distance = abs(left_d3_distal_dactylion[1] - left_ankle[1])
                left_pixel_distances_per_frame.append(left_vertical_distance)
    
    if not right_pixel_distances_per_frame or not left_pixel_distances_per_frame:
        print("No valid pixel distances could be calculated.")
        return None
    
    right_neutral_pixel_distance = np.mean(right_pixel_distances_per_frame[:NEUTRAL_POSE_FRAMES])
    left_neutral_pixel_distance = np.mean(left_pixel_distances_per_frame[:NEUTRAL_POSE_FRAMES])
    if right_neutral_pixel_distance == 0 or left_neutral_pixel_distance == 0:
        print("Neutral pixel distance is 0, cannot calculate scaling factor.")
        return None 
    
    right_delta_pixel_distance = right_neutral_pixel_distance - (min(right_pixel_distances_per_frame))
    left_delta_pixel_distance = left_neutral_pixel_distance - (min(left_pixel_distances_per_frame))
    mean_delta_pixel_distance = (right_delta_pixel_distance + left_delta_pixel_distance) / 2
    mean_delta_pixel_distance_scaled = mean_delta_pixel_distance * scaling_factor
    return mean_delta_pixel_distance_scaled

def calculate_frontal_flexion_trunk_inclination(pose_estimations):
    angles_per_frame = []
    shoulder_idx = KEYPOINTS_MAP['right_shoulder']
    hip_idx = KEYPOINTS_MAP['right_hip']
    keypoint_indices = [shoulder_idx, hip_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                shoulder = keypoints[shoulder_idx]
                hip = keypoints[hip_idx]
                trunk_vector = shoulder - hip
                vert_vec = np.array([0, -1])
                angle_rad = math.atan2(np.linalg.det([trunk_vector, vert_vec]), np.dot(trunk_vector, vert_vec))
                angles_per_frame.append(math.degrees(angle_rad))

    if not angles_per_frame:
        print("No valid angles could be calculated.")
        return None

    initial_angle = np.mean(angles_per_frame[:NEUTRAL_POSE_FRAMES])
    max_flexion_angle = min(angles_per_frame)
    flexion_rom = initial_angle - max_flexion_angle

    return flexion_rom

def calculate_intermalleolar_distance(pose_estimations,scaling_factor):
    pixel_distances_per_frame = []
    right_ankle_idx = KEYPOINTS_MAP['right_ankle']
    left_ankle_idx = KEYPOINTS_MAP['left_ankle']
    keypoint_indices = [right_ankle_idx, left_ankle_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                right_ankle = keypoints[right_ankle_idx]
                left_ankle = keypoints[left_ankle_idx]
                pixel_distance = np.linalg.norm(right_ankle - left_ankle)
                pixel_distances_per_frame.append(pixel_distance)
    
    if not pixel_distances_per_frame:
        print("No valid pixel distances could be calculated.")
        return None
    max_pixel_distance = max(pixel_distances_per_frame)
    max_distance_scaled = max_pixel_distance * scaling_factor

    return max_distance_scaled

def calculate_cervical_lateral_flexion(pose_estimations):
    angles_per_frame = []
    left_ear_idx = KEYPOINTS_MAP['left_ear']
    right_ear_idx = KEYPOINTS_MAP['right_ear']
    keypoint_indices = [left_ear_idx, right_ear_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                try:
                    left_ear = keypoints[left_ear_idx]
                    right_ear = keypoints[right_ear_idx]
                    ear_to_ear_vec = left_ear  - right_ear
                    horizontal_vec = np.array([1, 0])
                    angle_rad = math.atan2(np.linalg.det([ear_to_ear_vec, horizontal_vec]), np.dot(ear_to_ear_vec, horizontal_vec))
                    angles_per_frame.append(math.degrees(angle_rad))
                except (IndexError, ValueError):
                    continue

    if not angles_per_frame:
        print("No valid angles could be calculated.")
        return None

    initial_angle = np.mean(angles_per_frame[:NEUTRAL_POSE_FRAMES])
    right_rom = max(angles_per_frame) - initial_angle
    left_rom = initial_angle - min(angles_per_frame)
    average_rom = (right_rom + left_rom) / 2

    return average_rom 

def calculate_cervical_rotation(pose_estimations):
    angles_per_frame = []
    left_ear_idx = KEYPOINTS_MAP['left_ear']
    right_ear_idx = KEYPOINTS_MAP['right_ear']
    keypoint_indices = [left_ear_idx, right_ear_idx]

    for frame_dict in pose_estimations:
        if 'instances' in frame_dict and len(frame_dict['instances']) > 0:
            participant_data = frame_dict['instances'][0]
            if 'keypoints' in participant_data and 'keypoint_scores' in participant_data:
                keypoints = np.array(participant_data['keypoints'])
                scores = np.array(participant_data['keypoint_scores'])
                if any(score < MIN_CONFIDENCE_SCORE for score in scores[keypoint_indices]):
                    continue
                try:
                    left_ear = keypoints[left_ear_idx]
                    right_ear = keypoints[right_ear_idx]
                    ear_to_ear_vec = right_ear - left_ear
                    horizontal_vec = np.array([1, 0])
                    angle_rad = math.atan2(np.linalg.det([ear_to_ear_vec, horizontal_vec]), np.dot(ear_to_ear_vec, horizontal_vec))
                    angles_per_frame.append(math.degrees(angle_rad))
                except (IndexError, ValueError):
                    continue

    if not angles_per_frame:
        print("No valid angles could be calculated.")
        return None

    initial_angle = np.mean(angles_per_frame[:NEUTRAL_POSE_FRAMES])
    right_rom = max(angles_per_frame) - initial_angle
    left_rom = initial_angle - min(angles_per_frame)
    average_rom = (right_rom + left_rom) / 2

    return average_rom 

def all_lateral_flexion(pose_estimations, knee_ankle_length):
    results = []
    scaling_factor = calculate_scaling_factor(pose_estimations, knee_ankle_length)
    results.append((calculate_lateral_flexion_trunk_inclination(pose_estimations), 'TrunkInclination'))
    results.append((calculate_lateral_flexion_finger_to_ankle(pose_estimations, scaling_factor), 'FingerToAnkle'))
    return results

def all_frontal_flexion(pose_estimations, knee_ankle_length):
    results = []
    results.append((calculate_frontal_flexion_trunk_inclination(pose_estimations), 'TrunkInclination'))
    return results

def all_hip_abduction(pose_estimations, knee_ankle_length):
    results = []
    scaling_factor = calculate_scaling_factor(pose_estimations, knee_ankle_length)
    results.append((calculate_intermalleolar_distance(pose_estimations, scaling_factor), 'IntermalleolarDistance'))
    return results 

def all_cervical_lateral_flexion(pose_estimations, knee_ankle_length):
    results = []
    results.append((calculate_cervical_lateral_flexion(pose_estimations), 'CervicalLateralFlexion'))
    return results

def all_cervical_rotation(pose_estimations, knee_ankle_length):
    results = []
    results.append((calculate_cervical_rotation(pose_estimations), 'CervicalRotation'))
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

        if file_info['test_type'] == 'Fingertofloor':
            measurement_results = all_lateral_flexion(pose_estimations, knee_ankle_length)
        elif file_info['test_type'] == 'Schobers':
            measurement_results = all_frontal_flexion(pose_estimations, knee_ankle_length)
        elif file_info['test_type'] == 'Intermalleolar':
            measurement_results = all_hip_abduction(pose_estimations, knee_ankle_length)
        elif file_info['test_type'] == 'Cervicalflexion':
            measurement_results = all_cervical_lateral_flexion(pose_estimations, knee_ankle_length)
        elif file_info['test_type'] == 'Cervicalrotation':
            measurement_results = all_cervical_rotation(pose_estimations, knee_ankle_length)
        else:
            print(f"Error: No analysis function found for test type '{file_info['test_type']}'.")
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