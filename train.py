import torch
from ultralytics import YOLO

def main():
    # 1. Check if NVIDIA CUDA GPU is available
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 2. Load a pre-trained YOLOv8 model (yolov8n is fast and ideal for small datasets)
    model = YOLO("yolov8n.pt")
    
    # 3. Train the model
    # epochs=50 means the model will look through the dataset 50 times
    # imgsz=640 resizes the images to 640x640 for optimized processing
    results = model.train(
        data="data.yaml",
        epochs=30,
        imgsz=640,
        device=device,
        workers=4
    )
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()