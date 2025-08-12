import torch
import numpy as np
import os
import csv
from mmaction.apis import inference_recognizer, init_recognizer

def load_label_mapping(label_map_path):
    """
    Load label mapping from a text file
    Expected format: each line contains "label_name label_id"
    """
    label_mapping = {}
    try:
        with open(label_map_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        label_name = ' '.join(parts[:-1])  # Everything except last part
                        label_id = int(parts[-1])  # Last part is the ID
                        label_mapping[label_id] = label_name
        print(f"Loaded {len(label_mapping)} labels from {label_map_path}")
        return label_mapping
    except FileNotFoundError:
        print(f"Error: Label map file '{label_map_path}' not found")
        return {}
    except Exception as e:
        print(f"Error loading label map: {str(e)}")
        return {}

def load_ground_truth(test_txt_path):
    """
    Load ground truth labels from test.txt file
    Expected format: each line contains "filename label_id"
    """
    ground_truth = {}
    try:
        with open(test_txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        filename = parts[0]
                        label_id = int(parts[1])
                        ground_truth[filename] = label_id
        print(f"Loaded ground truth for {len(ground_truth)} videos from {test_txt_path}")
        return ground_truth
    except FileNotFoundError:
        print(f"Warning: Ground truth file '{test_txt_path}' not found. Continuing without ground truth.")
        return {}
    except Exception as e:
        print(f"Error loading ground truth: {str(e)}")
        return {}

def get_top_predictions(result, label_mapping, top_k=5):
    """
    Extract top k predictions from MMAction2 result
    """
    pred_scores = result.pred_score.cpu().numpy()
    top_indices = np.argsort(pred_scores)[-top_k:][::-1]
    top_scores = pred_scores[top_indices]
    
    predictions = []
    for idx, score in zip(top_indices, top_scores):
        action_name = label_mapping.get(idx, f"Class_{idx}")
        confidence = score * 100
        predictions.append(f"{action_name} ({confidence:.2f}%)")
    
    return predictions, top_indices[0]  # Return top prediction index

def process_video(model, video_path, label_mapping):
    """
    Process a single video and return top 5 predictions
    """
    try:
        result = inference_recognizer(model, video_path)
        predictions, top_prediction_idx = get_top_predictions(result, label_mapping)
        return predictions, top_prediction_idx
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return ["Error"] * 5, -1

def main():
    # Configuration - modify these paths as needed
    config_path = r'D:\github praticse\hello\mmaction2\configs\recognition\tsn\tsn_imagenet-pretrained-r50_8xb32-1x1x5-100e_kinetics400-rgb.py'
    checkpoint_path = r'D:\github praticse\hello\mmaction2\work_dir\work_dirs\tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb\epoch_100.pth'
    test_folder = r'D:\github praticse\hello\mmaction2\dataset\test'
    label_map_path = r'D:\github praticse\hello\mmaction2\dataset\label_map.txt'
    test_txt_path = r'D:\github praticse\hello\mmaction2\dataset\test_list.txt'
    output_csv = r'D:\github praticse\hello\mmaction2\output\prediction.csv'
    
    # Verify file paths exist
    for path in [config_path, checkpoint_path, label_map_path, test_folder]:
        if not os.path.exists(path):
            print(f"Error: Path '{path}' does not exist. Please check the path.")
            return
    
    # Load label mapping
    label_mapping = load_label_mapping(label_map_path)
    if not label_mapping:
        print("Error: Could not load label mapping. Exiting.")
        return
    
    # Load ground truth (optional)
    ground_truth = load_ground_truth(test_txt_path)
    has_ground_truth = len(ground_truth) > 0
    
    print("Loading model...")
    # Build the model from config and checkpoint
    try:
        model = init_recognizer(config_path, checkpoint_path, device='cpu')
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return
    
    # Get all video files from test folder
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    
    for file in os.listdir(test_folder):
        if any(file.lower().endswith(ext) for ext in video_extensions):
            video_files.append(file)
    
    print(f"Found {len(video_files)} video files to process")
    
    # Process videos and collect results
    results = []
    correct_predictions = 0
    total_with_ground_truth = 0
    
    for i, video_file in enumerate(video_files, 1):
        video_path = os.path.join(test_folder, video_file)
        print(f"Processing {i}/{len(video_files)}: {video_file}")
        
        predictions, top_prediction_idx = process_video(model, video_path, label_mapping)
        
        # Check if prediction is correct (if ground truth available)
        is_correct = "N/A"
        ground_truth_label = "N/A"
        
        if has_ground_truth and video_file in ground_truth:
            ground_truth_idx = ground_truth[video_file]
            ground_truth_label = label_mapping.get(ground_truth_idx, f"Class_{ground_truth_idx}")
            is_correct = "Yes" if top_prediction_idx == ground_truth_idx else "No"
            
            if top_prediction_idx == ground_truth_idx:
                correct_predictions += 1
            total_with_ground_truth += 1
        
        # Add results to list
        if has_ground_truth:
            results.append([video_file] + predictions + [ground_truth_label, is_correct])
        else:
            results.append([video_file] + predictions)
    
    # Write results to CSV
    print(f"\nWriting results to {output_csv}...")
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        
        # Write header
        if has_ground_truth:
            header = ['Filename', 'Prediction_1', 'Prediction_2', 'Prediction_3', 'Prediction_4', 'Prediction_5', 'Ground_Truth', 'Correct']
        else:
            header = ['Filename', 'Prediction_1', 'Prediction_2', 'Prediction_3', 'Prediction_4', 'Prediction_5']
        writer.writerow(header)
        
        # Write data
        writer.writerows(results)
    
    print(f"Results saved to {output_csv}")
    print(f"Processed {len(results)} videos successfully!")
    
    # Print accuracy if ground truth was available
    if has_ground_truth and total_with_ground_truth > 0:
        accuracy = (correct_predictions / total_with_ground_truth) * 100
        print(f"\nAccuracy: {correct_predictions}/{total_with_ground_truth} ({accuracy:.2f}%)")

if __name__ == "__main__":
    main()