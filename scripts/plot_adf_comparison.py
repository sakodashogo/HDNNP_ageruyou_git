#!/usr/bin/env python3
"""
scripts/plot_adf_comparison.py

指定された2つのデータグループの角度分布関数 (ADF) を原子トリプレットごとに計算し、
分布とその差分を比較・可視化する。さらに、特徴的な角度の比較と不足角度の分析レポートを出力する。
"""
import sys
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from scripts.analyze_angle_distributions import get_all_angles_from_files

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")

def analyze_characteristic_angles(hist, bin_centers, label):
    """特徴的な角度付近の強度を分析し、レポートを返す"""
    characteristic_angles = { '60': 60.0, '90': 90.0, '109.5': 109.5, '120': 120.0, '180': 180.0 }
    report_lines = [f"  - {label} - Intensity at Characteristic Angles:"]
    
    for name, angle in characteristic_angles.items():
        idx = np.abs(bin_centers - angle).argmin()
        intensity = hist[idx]
        report_lines.append(f"    - ~{name:<5s}° : {intensity:.4f}")
    
    return "\n".join(report_lines) + "\n"

def analyze_and_report_lacking_angles_sorted(bin_edges, hist_train, hist_test, triplet, threshold):
    """不足している角度範囲を計算し、差の大きさでソートしてレポートを返す"""
    diff = hist_test - hist_train
    lacking_indices = np.where((diff > threshold) & (hist_test > hist_train))[0]

    if lacking_indices.size == 0:
        return ""

    lacking_ranges = []
    for idx in lacking_indices:
        ang_start, ang_end = bin_edges[idx], bin_edges[idx + 1]
        diff_val = diff[idx]
        lacking_ranges.append((ang_start, ang_end, diff_val))
    
    lacking_ranges.sort(key=lambda x: x[2], reverse=True)

    report_lines = [f"  - Lacking Angle Ranges in Training Data (sorted by difference):"]
    for ang_start, ang_end, diff_val in lacking_ranges:
        report_lines.append(
            f"    - Range [{ang_start:5.1f} - {ang_end:5.1f} deg]: Test data is {diff_val*100:.2f}% more frequent."
        )
    return "\n".join(report_lines)

def main():
    parser = argparse.ArgumentParser(description="Advanced ADF Comparison Analysis for HDNNP.")
    # (引数の定義は変更なし)
    parser.add_argument('--group1-files', type=Path, nargs='+', required=True, help="List of .npz file paths for Group 1 (Train).")
    parser.add_argument('--group2-files', type=Path, nargs='+', required=True, help="List of .npz file paths for Group 2 (Test).")
    parser.add_argument('--output-dir', '-o', type=Path, required=True, help="Directory to save the output plots and reports.")
    parser.add_argument('--r-cut', type=float, default=7.0, help="Cutoff radius for neighbor search.")
    parser.add_argument('--n-bins', type=int, default=90, help="Number of bins for the angle histogram.")
    parser.add_argument('--diff-threshold', type=float, default=0.005, help="Threshold for reporting lacking data (0.5%).")
    args = parser.parse_args()
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output plots will be saved to: {args.output_dir.resolve()}")

    Z2ELEMENT = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}
    group1_file_stems = [p.stem for p in args.group1_files]
    group2_file_stems = [p.stem for p in args.group2_files]
    processed_dir = args.group1_files[0].parent

    log("Calculating angles for Group 1 (Train)...")
    group1_angles = get_all_angles_from_files(group1_file_stems, processed_dir, args.r_cut, Z2ELEMENT)
    
    log("Calculating angles for Group 2 (Test)...")
    group2_angles = get_all_angles_from_files(group2_file_stems, processed_dir, args.r_cut, Z2ELEMENT)

    all_triplets = sorted(list(set(group1_angles.keys()) | set(group2_angles.keys())))
    
    all_reports = {}
    triplet_diff_scores = {}

    for triplet in all_triplets:
        log(f"Analyzing and plotting ADF for triplet: {triplet}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

        triplet_report = [f"--- Analysis for Triplet: {triplet} ---"]

        angle_list_g1 = group1_angles.get(triplet, [])
        hist_g1, bin_edges = np.histogram(angle_list_g1, bins=args.n_bins, range=(0, 180), density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        triplet_report.append(analyze_characteristic_angles(hist_g1, bin_centers, "Group 1 (Train)"))
        if angle_list_g1:
             axes[0].hist(angle_list_g1, bins=bin_edges, density=True, 
                    alpha=0.7, label=f'Group 1 (Train) ({len(angle_list_g1)} angles)', color='blue')

        angle_list_g2 = group2_angles.get(triplet, [])
        hist_g2, _ = np.histogram(angle_list_g2, bins=bin_edges, density=True)
        
        triplet_report.append(analyze_characteristic_angles(hist_g2, bin_centers, "Group 2 (Test)"))
        if angle_list_g2:
            axes[0].hist(angle_list_g2, bins=bin_edges, density=True,
                    alpha=0.7, label=f'Group 2 (Test) ({len(angle_list_g2)} angles)', color='red')

        axes[0].set_ylabel('Probability Density', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, which='both', linestyle='-', linewidth=0.5)
        axes[0].minorticks_on()
        axes[0].grid(which='minor', linestyle=':', linewidth=0.5)

        diff = hist_g2 - hist_g1
        bar_width = bin_edges[1] - bin_edges[0]
        axes[1].bar(bin_centers, diff, width=bar_width, color='green', alpha=0.7)
        axes[1].axhline(0, color='grey', linestyle='--', linewidth=1)
        axes[1].set_xlabel('Angle (degrees)', fontsize=12)
        axes[1].set_ylabel('Difference (Test - Train)')
        axes[1].grid(True, which='both', linestyle='-', linewidth=0.5)

        lacking_report = analyze_and_report_lacking_angles_sorted(bin_edges, hist_g1, hist_g2, triplet, args.diff_threshold)
        if lacking_report:
            triplet_report.append(lacking_report)
        
        diff_score = np.sum(np.abs(diff)) * bar_width
        triplet_diff_scores[triplet] = diff_score
        triplet_report.insert(1, f"  - Overall Difference Score: {diff_score:.4f}\n")

        fig.suptitle(f'ADF Analysis for {triplet} (Difference Score: {diff_score:.4f})', fontsize=16, fontweight='bold')
        axes[0].set_xlim(0, 180)
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        plt.savefig(args.output_dir / f"adf_{triplet}.png", dpi=300)
        plt.close(fig)
        
        all_reports[triplet] = "\n".join(triplet_report)

    sorted_triplets = sorted(triplet_diff_scores.items(), key=lambda item: item[1], reverse=True)
    
    report_path = args.output_dir / "adf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("                  ADF Analysis Summary Report\n")
        f.write("="*70 + "\n\n")

        f.write("--- Top 5 Triplets with Largest Difference ---\n")
        for triplet, score in sorted_triplets[:5]:
            f.write(f"  - {triplet:<15}: {score:.4f}\n")
        f.write("\n" + "="*70 + "\n\n")

        for triplet, score in sorted_triplets:
            f.write(all_reports[triplet] + "\n\n")
            
    log(f"Saved full ADF analysis report to: {report_path}")

if __name__ == '__main__':
    main()