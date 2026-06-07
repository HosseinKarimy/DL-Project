import os
import json
import random
import shutil
import glob

# ==================== PATH CONFIGURATION ====================
# Path to the directory containing your 90 images and JSON files
SOURCE_DIR = "./extracted_frames" 

# Path to the output directory where the YOLO structure will be built
OUTPUT_DIR = "./jerry_dataset"

# Dataset split ratio (0.8 means 80% for training, 20% for validation)
TRAIN_RATIO = 0.8
# ============================================================

def create_yolo_directories(base_dir):
    """Creates the standard standard folder structure required by YOLO."""
    dirs = [
        os.path.join(base_dir, 'images', 'train'),
        os.path.join(base_dir, 'images', 'val'),
        os.path.join(base_dir, 'labels', 'train'),
        os.path.join(base_dir, 'labels', 'val')
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs

def convert_json_to_yolo(json_path, img_width, img_height):
    """Converts AnyLabeling rectangle coordinates to normalized YOLO format."""
    yolo_lines = []
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        for shape in data.get('shapes', []):
            # Target only the 'jerry' class (case-insensitive check)
            if shape['label'].lower() == 'jerry':
                points = shape['points']
                # AnyLabeling stores rectangles using two points: [top_left, bottom_right]
                x1, y1 = points[0]
                x2, y2 = points[1]
                
                # Calculate bounding box dimensions and center coordinates
                box_width = abs(x2 - x1)
                box_height = abs(y2 - y1)
                x_center = min(x1, x2) + (box_width / 2.0)
                y_center = min(y1, y2) + (box_height / 2.0)
                
                # Normalize values relative to total image resolution
                x_center /= img_width
                y_center /= img_height
                box_width /= img_width
                box_height /= img_height
                
                # Class index 0 represents Jerry
                class_id = 0 
                yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
                
    return yolo_lines

def main():
    # 1. Create target directories
    create_yolo_directories(OUTPUT_DIR)
    
    # 2. Find all images inside the source folder
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(SOURCE_DIR, ext)))
        
    if not image_paths:
        print(f"Error: No images found in '{SOURCE_DIR}'! Please double-check the path.")
        return
        
    print(f"Found {len(image_paths)} images. Splitting dataset...")
    
    # 3. Shuffle dataset randomly to ensure a balanced split
    random.seed(42)  # Fixed seed guarantees reproducible results
    random.shuffle(image_paths)
    
    # 4. Calculate split indices
    split_index = int(len(image_paths) * TRAIN_RATIO)
    train_images = image_paths[:split_index]
    val_images = image_paths[split_index:]
    
    dataset_splits = {'train': train_images, 'val': val_images}
    
    # 5. Process splits and copy files
    for split_name, images in dataset_splits.items():
        print(f"Processing '{split_name}' set ({len(images)} images)...")
        for img_path in images:
            img_name = os.path.basename(img_path)
            base_name, _ = os.path.splitext(img_name)
            
            # Locate corresponding metadata file
            json_path = os.path.join(SOURCE_DIR, f"{base_name}.json")
            
            # Default resolution if JSON file does not exist (fallback option)
            img_width, img_height = 1280, 720 
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                    img_width = meta.get('imageWidth', img_width)
                    img_height = meta.get('imageHeight', img_height)
            
            # Construct target destination paths
            dest_img_path = os.path.join(OUTPUT_DIR, 'images', split_name, img_name)
            dest_label_path = os.path.join(OUTPUT_DIR, 'labels', split_name, f"{base_name}.txt")
            
            # Move image copy to target directory
            shutil.copy(img_path, dest_img_path)
            
            # Generate normalized annotations
            yolo_lines = convert_json_to_yolo(json_path, img_width, img_height)
            
            # Write out text file (creates empty files for background frames lacking jerry)
            with open(dest_label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))
                
    print("\nDataset preparation completed successfully!")
    print(f"YOLO structured data is saved in: '{OUTPUT_DIR}'")

if __name__ == "__main__":
    main()