"""
False Positive Analysis Module for Industrial Fire and Smoke Detection
Specific Focus: Dissecting Smoke Ambiguity & False Positives (Clouds, Fog/Steam, Artificial Lighting, Dust)
Author: Nguyen Duc Manh (Lead), Nguyen Van An - Class KNU K23
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from ultralytics import YOLO

class FalsePositiveAnalyzer:
    def __init__(self, model_path, distractor_dir=None, conf_smoke=0.55, conf_fire=0.45):
        self.model = YOLO(model_path)
        self.conf_smoke = conf_smoke
        self.conf_fire = conf_fire
        self.distractor_dir = distractor_dir
        self.categories = {
            'clouds': 'Mây tầng thấp (Clouds)',
            'fog_steam': 'Hơi nước & Sương mù (Steam/Fog)',
            'artificial_lights': 'Đèn cao áp & Tia lửa hàn (Lighting/Welding)',
            'industrial_dust': 'Bụi mịn xưởng (Dust/Powder)'
        }

    def run_benchmark_on_distractors(self, test_manifest):
        """
        test_manifest: dictionary or json file mapping category -> list of image paths
        """
        results = {}
        print("=" * 70)
        print("RUNNING FALSE POSITIVE ANALYSIS ACROSS DISTRACTOR CATEGORIES")
        print(f"Confidence Thresholds: Fire={self.conf_fire}, Smoke={self.conf_smoke}")
        print("=" * 70)

        for cat_key, cat_name in self.categories.items():
            img_list = test_manifest.get(cat_key, [])
            total_images = len(img_list)
            if total_images == 0:
                # Mock simulation or placeholder if running on synthetic distractor lists
                continue

            false_smoke_count = 0
            false_fire_count = 0
            clean_count = 0

            for img_path in img_list:
                preds = self.model.predict(img_path, verbose=False)[0]
                has_fp_fire = False
                has_fp_smoke = False

                for box in preds.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    if cls_id == 0 and conf >= self.conf_fire: # Fire
                        has_fp_fire = True
                    elif cls_id == 1 and conf >= self.conf_smoke: # Smoke
                        has_fp_smoke = True

                if has_fp_smoke:
                    false_smoke_count += 1
                if has_fp_fire:
                    false_fire_count += 1
                if not has_fp_fire and not has_fp_smoke:
                    clean_count += 1

            fpr_smoke = (false_smoke_count / total_images) * 100
            fpr_fire = (false_fire_count / total_images) * 100
            total_fpr = ((total_images - clean_count) / total_images) * 100

            results[cat_key] = {
                'category_name': cat_name,
                'total_samples': total_images,
                'false_smoke_detections': false_smoke_count,
                'false_fire_detections': false_fire_count,
                'clean_samples': clean_count,
                'fpr_smoke_pct': round(fpr_smoke, 2),
                'fpr_fire_pct': round(fpr_fire, 2),
                'total_fpr_pct': round(total_fpr, 2)
            }

            print(f"[*] {cat_name:<35} | Total: {total_images:4d} | FP Smoke: {false_smoke_count:3d} ({fpr_smoke:5.1f}%) | FP Fire: {false_fire_count:3d} ({fpr_fire:5.1f}%) | Total FPR: {total_fpr:5.1f}%")

        return results

    def plot_fp_breakdown(self, results, output_image_path="docs/false_positive_breakdown.png"):
        """
        Plots a grouped bar chart comparing FPR across distractor types
        """
        if not results:
            print("[!] No results to plot.")
            return

        categories = [v['category_name'].split('(')[0].strip() for v in results.values()]
        fpr_smoke = [v['fpr_smoke_pct'] for v in results.values()]
        fpr_fire = [v['fpr_fire_pct'] for v in results.values()]
        total_fpr = [v['total_fpr_pct'] for v in results.values()]

        x = np.arange(len(categories))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 6))
        rects1 = ax.bar(x - width, fpr_smoke, width, label='FP Khói (Smoke)', color='#708090')
        rects2 = ax.bar(x, fpr_fire, width, label='FP Lửa (Fire)', color='#FF4500')
        rects3 = ax.bar(x + width, total_fpr, width, label='Tổng FPR (%)', color='#DC143C')

        ax.set_ylabel('Tỷ lệ Báo động Giả - FPR (%)', fontsize=12)
        ax.set_title('Phân tích Dương tính giả (False Positives) theo Tác nhân Gây nhiễu', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=10)
        ax.legend(fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        # Attach values on bars
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height}%',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)

        autolabel(rects1)
        autolabel(rects2)
        autolabel(rects3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
        plt.savefig(output_image_path, dpi=300)
        print(f"[+] Saved False Positive Chart to: {output_image_path}")
        plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate False Positives for Fire & Smoke")
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt weights")
    parser.add_argument("--conf_smoke", type=float, default=0.55)
    parser.add_argument("--conf_fire", type=float, default=0.45)
    parser.add_argument("--output_chart", type=str, default="docs/false_positive_breakdown.png")
    args = parser.parse_args()

    analyzer = FalsePositiveAnalyzer(
        model_path=args.weights,
        conf_smoke=args.conf_smoke,
        conf_fire=args.conf_fire
    )
    print("Analyzer ready. Run on manifest or integrated test script.")
