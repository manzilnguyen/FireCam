"""
Training Pipeline for Industrial Fire and Smoke Detection (YOLOv8)
Reference: de Venâncio et al., Neural Computing and Applications, 2022
Team: Nguyen Duc Manh (Lead), Nguyen Van An - Class KNU K23 - Mentor: TS. Ngo Huu Huy
Platform: Kaggle Cloud Platform (NVIDIA Tesla T4 GPU)
"""

import os
import sys
import argparse
from pathlib import Path
from ultralytics import YOLO

def train_yolov8(
    model_type="yolov8n.pt",
    data_yaml="configs/dfire_surveillance.yaml",
    epochs=50,
    batch_size=32,
    imgsz=640,
    device=0,
    project_name="runs/dfire_train",
    experiment_name="yolov8n_dfire"
):
    print("=" * 70)
    print("STARTING INDUSTRIAL FIRE & SMOKE TRAINING ON KAGGLE")
    print(f"Model Architecture  : {model_type}")
    print(f"Dataset Config      : {data_yaml}")
    print(f"Epochs              : {epochs}")
    print(f"Batch Size          : {batch_size}")
    print(f"Input Resolution    : {imgsz}x{imgsz}")
    print(f"Target Output Dir   : {project_name}/{experiment_name}")
    print("=" * 70)

    # Initialize YOLOv8 model from pretrained COCO weights
    model = YOLO(model_type)

    # Train model with tailored hyperparameters for fire & amorphous smoke
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=project_name,
        name=experiment_name,
        exist_ok=True,
        # Optimizer & Learning rate schedule
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        # Specialized Augmentation for Smoke & False Positive reduction
        mosaic=1.0,           # Mosaic augmentation on initial epochs
        close_mosaic=10,      # Disable mosaic in last 10 epochs for stable boundary regression
        mixup=0.15,           # Blend images for translucent smoke modeling
        hsv_h=0.015,          # Low hue shift to keep flame color realistic
        hsv_s=0.7,            # High saturation variation
        hsv_v=0.4,            # Brightness variation for day/night factory shifts
        degrees=10.0,         # Slight camera tilt
        translate=0.1,        # Shift view
        scale=0.5,            # Scale invariance for distant vs close smoke
        shear=2.0,
        perspective=0.0001,
        flipud=0.0,           # Smoke and fire naturally rise upwards (avoid vertical flip)
        fliplr=0.5,           # Horizontal flip is valid
        # Evaluation & checkpoints
        val=True,
        save=True,
        save_period=5,
        plots=True,
        verbose=True
    )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Best model saved at: {os.path.join(project_name, experiment_name, 'weights', 'best.pt')}")
    print("=" * 70)
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train YOLOv8 on D-Fire Dataset")
    parser.add_argument("--model", type=str, default="yolov8n.pt", choices=["yolov8n.pt", "yolov8s.pt"])
    parser.add_argument("--data", type=str, default="configs/dfire_surveillance.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=0)
    parser.add_argument("--name", type=str, default="yolov8n_dfire_exp")
    args = parser.parse_args()

    train_yolov8(
        model_type=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        experiment_name=args.name
    )
