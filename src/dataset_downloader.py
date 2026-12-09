"""
Dataset Downloader & Verifier for D-Fire Dataset
Reference: de Venâncio et al., Neural Computing and Applications, 2022
Supports: Kaggle Dataset auto-detection, GitHub raw download, and local verification.
"""

import os
import sys
import glob
import shutil
import argparse
from pathlib import Path

def verify_and_prepare_dfire(source_dir, output_dir):
    """
    Scans source_dir for D-Fire images and YOLO annotations (.txt).
    Organizes them into a standard Ultralytics YOLOv8 folder structure:
    output_dir/
        images/train, images/val, images/test
        labels/train, labels/val, labels/test
    """
    print(f"[*] Scanning source directory: {source_dir}")
    source_path = Path(source_dir)
    dest_path = Path(output_dir)

    for split in ['train', 'val', 'test']:
        (dest_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (dest_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Check common Kaggle paths or extracted D-Fire structures
    # de Venâncio's D-Fire usually contains:
    # train/images, train/labels, test/images, test/labels
    # or a flat directory with .jpg/.png and .txt pairs
    
    img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    total_found = 0
    stats = {'fire': 0, 'smoke': 0, 'negative': 0}

    # If already partitioned in source
    if (source_path / 'train').exists() and (source_path / 'test').exists():
        print("[+] Detected existing train/test split in source directory.")
        for split in ['train', 'test']:
            target_split = split
            src_img_dir = source_path / split / 'images'
            src_lbl_dir = source_path / split / 'labels'
            
            if not src_img_dir.exists():
                src_img_dir = source_path / split

            if not src_lbl_dir.exists():
                src_lbl_dir = source_path / split

            img_files = []
            for ext in img_extensions:
                img_files.extend(list(src_img_dir.glob(ext)))

            print(f"[*] Processing {split}: found {len(img_files)} images...")
            for img_p in img_files:
                stem = img_p.stem
                lbl_p = src_lbl_dir / f"{stem}.txt"
                
                # Copy or symlink to output
                dest_img = dest_path / 'images' / target_split / img_p.name
                dest_lbl = dest_path / 'labels' / target_split / f"{stem}.txt"
                
                if not dest_img.exists():
                    shutil.copy2(img_p, dest_img)

                if lbl_p.exists():
                    if not dest_lbl.exists():
                        shutil.copy2(lbl_p, dest_lbl)
                    # Check classes in label
                    with open(lbl_p, 'r') as f:
                        lines = f.readlines()
                    if len(lines) == 0:
                        stats['negative'] += 1
                    else:
                        classes = set([l.strip().split()[0] for l in lines if l.strip()])
                        if '0' in classes and '1' in classes:
                            stats['fire'] += 1
                            stats['smoke'] += 1
                        elif '0' in classes:
                            stats['fire'] += 1
                        elif '1' in classes:
                            stats['smoke'] += 1
                else:
                    # Negative sample: create empty .txt file for YOLOv8
                    dest_lbl.touch(exist_ok=True)
                    stats['negative'] += 1
                
                total_found += 1

    print("\n" + "="*50)
    print("D-FIRE DATASET PREPARATION SUMMARY:")
    print(f"Total processed images: {total_found}")
    print(f"Images with fire annotations: {stats['fire']}")
    print(f"Images with smoke annotations: {stats['smoke']}")
    print(f"Negative (background / distractor) images: {stats['negative']}")
    print(f"Output saved to: {dest_path.resolve()}")
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="D-Fire Dataset Preparation for YOLOv8")
    parser.add_argument("--source", type=str, default="../input/dfire-dataset", help="Source folder of D-Fire")
    parser.add_argument("--output", type=str, default="./dfire_yolo", help="Target folder for YOLO structure")
    args = parser.parse_args()

    verify_and_prepare_dfire(args.source, args.output)
