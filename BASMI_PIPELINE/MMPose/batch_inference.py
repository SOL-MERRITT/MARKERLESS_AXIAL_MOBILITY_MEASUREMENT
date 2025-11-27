import os
from mmpose.apis import MMPoseInferencer

def run_batch_inference():
    INPUT_VIDEO_DIR = 'Input_Participant_Videos'
    ESTIMATION_OUTPUT_DIR = 'Pose_Estimation_Outputs'
  
    if not os.path.exists(INPUT_VIDEO_DIR):
        print(f"Error: Input directory '{INPUT_VIDEO_DIR}' does not exist.")
        return

    os.makedirs(ESTIMATION_OUTPUT_DIR, exist_ok=True)
    
    print(f"Initialising inferencer")
    try:
        inferencer = MMPoseInferencer(pose2d='wholebody', device='cpu')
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
            inferred_pose_data = inferencer(input_video_path, pred_out_dir=ESTIMATION_OUTPUT_DIR)
            
            for _ in inferred_pose_data:
                pass
                
            if os.path.exists(output_json_path):
                print(f"Saved estimation to '{output_json_path}'")
            else:
                print(f"Warning: Expected output file '{output_json_path}' not found")
                created_files = [f for f in os.listdir(ESTIMATION_OUTPUT_DIR) if video_filename.replace('.mp4', '') in f]
                if created_files:
                    print(f"Created files: {created_files}")
                
        except Exception as e:
            print(f"Error processing '{video_filename}': {e}")
            continue
        
    print("\nBatch inference complete.")

if __name__ == "__main__":
    run_batch_inference()