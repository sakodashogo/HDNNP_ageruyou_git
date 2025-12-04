#!/usr/bin/env python3
"""
scripts/analyze_angle_distributions.py

訓練データとテストデータ全体の結合角分布（ADF）を、
中心原子と隣接原子の3体の組み合わせ（トリプレット）ごとに計算し、
分布を比較・可視化することで、データセット間の統計的な3体相関の違いを分析する。
さらに、訓練データに不足している可能性のある角度範囲を特定し、レポートを出力する。
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
import pandas as pd
import random
from itertools import combinations
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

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

def get_all_angles_from_files(file_list, processed_dir, r_cut, z2element):
    """指定されたファイルリストから、原子トリプレットごとの角度リストを計算する"""
    angles_by_triplet = {}
    
    for file_stem in tqdm(file_list, desc="Calculating all bond angles"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        N_atoms = R.shape[0]

        for i in range(N_atoms):
            center_pos = R[i]
            center_species = z2element.get(int(Z[i]))
            if center_species is None: continue
            
            # 中心原子iの隣接原子ベクトルを取得
            neighbor_vectors = {} # key: neighbor_index, value: vector
            for j in range(N_atoms):
                if i == j: continue
                diff = R[j] - center_pos
                diff_mic = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                dist = np.linalg.norm(diff_mic)
                if dist < r_cut:
                    neighbor_vectors[j] = diff_mic
            
            if len(neighbor_vectors) < 2:
                continue

            # 隣接原子のペアから角度を計算し、トリプレットごとに格納
            for j_idx, k_idx in combinations(neighbor_vectors.keys(), 2):
                vec1 = neighbor_vectors[j_idx]
                vec2 = neighbor_vectors[k_idx]
                
                cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180.0 / np.pi

                neighbor1_species = z2element.get(int(Z[j_idx]))
                neighbor2_species = z2element.get(int(Z[k_idx]))
                if neighbor1_species is None or neighbor2_species is None: continue

                triplet_name = f"{'-'.join(sorted([neighbor1_species, neighbor2_species]))}-({center_species})"
                
                if triplet_name not in angles_by_triplet:
                    angles_by_triplet[triplet_name] = []
                angles_by_triplet[triplet_name].append(angle)

    return angles_by_triplet

def analyze_and_report_lacking_angles(
    bin_edges, hist_train, hist_test, triplet, threshold=0.01 # angle_bins を bin_edges に変更
):
    """
    正規化された角度ヒストグラムを比較し、訓練データに不足している領域を特定して文字列を返す。
    """
    diff = hist_test - hist_train
    lacking_indices = np.where((diff > threshold) & (hist_test > hist_train))[0]

    if lacking_indices.size == 0:
        return ""

    report_lines = [f"  - {triplet}:"]
    
    for idx in lacking_indices:
        # bin_edges を使って範囲を正しく取得
        angle_start = bin_edges[idx]
        angle_end = bin_edges[idx+1]
        report_lines.append(
            f"    - Angle Range [{angle_start:.1f} - {angle_end:.1f} deg]: "
            f"Test data is {diff[idx]*100:.2f}% more frequent."
        )
    return "\n".join(report_lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze and compare overall Angular Distribution Functions (ADFs).")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--n-bins', type=int, default=90,
                        help="Number of bins for the angle histogram (0-180 degrees).")
    parser.add_argument('--diff-threshold', type=float, default=0.005,
                        help="Threshold for highlighting significant differences in distributions (default: 0.005 = 0.5%%).")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "angle_distribution_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- configから設定を読み込む ---
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        log("Error: config_used.json not found.", level="ERROR")
        sys.exit(1)
        
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    R_CUT = config_data.get('R_CUT', 7.0)
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}

    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR")
        sys.exit(1)
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)

    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    log("Calculating angles for the entire training set...")
    train_angles = get_all_angles_from_files(train_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT)
    
    log("Calculating angles for the entire test set...")
    test_angles = get_all_angles_from_files(test_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT)

    # --- ADFの計算とプロット ---
    all_triplets = sorted(list(set(train_angles.keys()) | set(test_angles.keys())))

    lacking_angle_report = []

    for triplet in all_triplets:
        log(f"Plotting ADF for triplet: {triplet}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        # Create a figure with two subplots, sharing the x-axis
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, 
                                 gridspec_kw={'height_ratios': [2, 1]})

        # --- Top Plot: Original ADFs ---
        # 訓練データのADF
        train_angle_list = train_angles.get(triplet, [])
        if train_angle_list:
            hist_train, bin_edges, _ = axes[0].hist(train_angle_list, bins=args.n_bins, range=(0, 180), density=True, 
                    alpha=0.7, label=f'Train ({len(train_angle_list)} angles)', color='blue')
        else:
            hist_train = np.zeros(args.n_bins)
            bin_edges = np.linspace(0, 180, args.n_bins + 1)

        # テストデータのADF
        test_angle_list = test_angles.get(triplet, [])
        if test_angle_list:
            hist_test, _, _ = axes[0].hist(test_angle_list, bins=args.n_bins, range=(0, 180), density=True,
                    alpha=0.7, label=f'Test ({len(test_angle_list)} angles)', color='red')
        else:
            hist_test = np.zeros(args.n_bins)
        
        axes[0].set_ylabel('Probability Density', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, which='both', linestyle='-', linewidth=0.5)

        # --- Bottom Plot: Difference (Test - Train) ---
        diff = hist_test - hist_train
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bar_width = bin_edges[1] - bin_edges[0]
        axes[1].bar(bin_centers, diff, width=bar_width, color='green', alpha=0.7)
        axes[1].axhline(0, color='grey', linestyle='--', linewidth=1)
        axes[1].set_xlabel('Angle (degrees)', fontsize=12)
        axes[1].set_ylabel('Difference')
        axes[1].grid(True, which='both', linestyle='-', linewidth=0.5)
        
        # --- Overall Figure Settings ---
        fig.suptitle(f'Angular Distribution Function (ADF) for {triplet} triplet', fontsize=16, fontweight='bold')
        if train_angle_list or test_angle_list:
            axes[0].set_xlim(0, 180)
            axes[1].set_xlim(0, 180)
        fig.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout for suptitle

        # 不足データの分析 (bin_edges を渡すように修正)
        report_text = analyze_and_report_lacking_angles(bin_edges, hist_train, hist_test, triplet, args.diff_threshold)
        if report_text:
            lacking_angle_report.append(report_text)
        
        plot_path = output_dir / f"adf_{triplet}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved ADF plot to: {plot_path}")
        
    # --- レポートをファイルに保存 ---
    if lacking_angle_report:
        report_path = output_dir / "lacking_angles_summary.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Summary of Potentially Lacking Angle Data in Training Set\n")
            f.write("="*60 + "\n")
            f.write("This report highlights angle ranges where the test set has a significantly higher\n")
            f.write("density of atom triplets compared to the training set. These might be candidate\n")
            f.write("environments to add to improve model accuracy.\n")
            f.write("="*60 + "\n\n")
            for report_section in lacking_angle_report:
                f.write(report_section + "\n\n")
        log(f"{BOLD}{YELLOW}Lacking angle data summary saved to: {report_path}{RESET}")
    else:
        log("No significant lacking angle data was detected based on the threshold.", level="INFO")


if __name__ == '__main__':
    main()