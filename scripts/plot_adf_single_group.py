#!/usr/bin/env python3
"""
scripts/plot_adf_single_group.py

指定された単一データグループの角度分布関数 (ADF) を原子トリプレットごとに計算し、
可視化するスクリプト。特徴的な角度の分析レポートも出力する。
"""
import sys
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd  # pandasをインポート

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from scripts.analyze_angle_distributions import get_all_angles_from_files # 既存の関数を再利用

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

def analyze_characteristic_angles(hist, bin_edges, label):
    """ADFにおいて特徴的な角度付近の強度を分析し、レポートとCSV用データを返す"""
    characteristic_angles = {
        '54.7 (Cubic)': 54.7,
        '60.0 (FCC/HCP)': 60.0,
        '63.4 (Icosahedral)': 63.4,
        '70.5 (BCC)': 70.5,
        '72.0 (Pentagonal)': 72.0,
        '90.0 (Octahedral/Cubic)': 90.0,
        '108.0 (Pentagonal)': 108.0,
        '109.5 (Tetrahedral/BCC)': 109.5,
        '116.6 (Icosahedral)': 116.6,
        '120.0 (Hexagonal)': 120.0,
        '144.0 (Amorphous)': 144.0,
        '180.0 (Linear/Octahedral)': 180.0,
    }
    report_lines = [f"  - {label} - Intensity at Characteristic Angles:"]
    angle_data_for_csv = {}

    for name, angle in characteristic_angles.items():
        idx = np.digitize(angle, bin_edges) - 1
        idx = np.clip(idx, 0, len(hist) - 1)
        
        intensity = hist[idx]
        report_lines.append(f"    - ~{name:<25s}: {intensity:.4f}")
        # CSV用のデータを保存（キーをシンプルにする）
        angle_key = name.split(' ')[0] # '54.7', '60.0'などをキーにする
        angle_data_for_csv[f"intensity_{angle_key}deg"] = intensity

    return "\n".join(report_lines) + "\n", angle_data_for_csv


def main():
    parser = argparse.ArgumentParser(description="Generate Angular Distribution Functions (ADFs) for a single data group.")
    parser.add_argument('--files', type=Path, nargs='+', required=True,
                        help="List of .npz file paths for the data group.")
    parser.add_argument('--output-dir', '-o', type=Path, required=True,
                        help="Directory to save the output plots and report.")
    parser.add_argument('--r-cut', type=float, default=hdnnp_config.R_CUT,
                        help=f"Cutoff radius for neighbor search (default: {hdnnp_config.R_CUT}).")
    parser.add_argument('--n-bins', type=int, default=90,
                        help="Number of bins for the angle histogram (0-180 degrees).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output will be saved to: {args.output_dir.resolve()}")

    Z2ELEMENT = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}
    file_stems = [p.stem for p in args.files]
    processed_dir = args.files[0].parent

    log("Calculating angles for the data group...")
    angles = get_all_angles_from_files(file_stems, processed_dir, args.r_cut, Z2ELEMENT)

    all_triplets = sorted(list(angles.keys()))
    all_reports = {}
    all_adf_data_for_csv = []

    for triplet in all_triplets:
        log(f"Analyzing and plotting ADF for triplet: {triplet}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        angle_list = angles.get(triplet, [])
        if not angle_list:
            all_reports[triplet] = f"--- ADF Analysis for Triplet: {triplet} ---\n  - No data found.\n"
            plt.close(fig)
            continue
        
        hist, bin_edges = np.histogram(angle_list, bins=args.n_bins, range=(0, 180), density=True)
        angle_report, angle_data_for_csv = analyze_characteristic_angles(hist, bin_edges, "Data Group")
        
        # CSV用データにトリプレット情報を追加
        angle_data_for_csv['triplet'] = triplet
        all_adf_data_for_csv.append(angle_data_for_csv)

        all_reports[triplet] = f"--- ADF Analysis for Triplet: {triplet} ---\n{angle_report}"
        ax.hist(angle_list, bins=bin_edges, density=True,
                alpha=0.7, label=f'Data Group ({len(angle_list)} angles)', color='royalblue')

        ax.set_title(f'Angular Distribution Function (ADF) for {triplet} triplet', fontsize=16, fontweight='bold')
        ax.set_xlabel("Angle (degrees)", fontsize=12)
        ax.set_ylabel("Probability Density", fontsize=12)
        ax.legend()
        ax.set_xlim(0, 180)

        ax.grid(True, which='major', linestyle='-', linewidth=0.5)
        ax.minorticks_on()
        ax.grid(True, which='minor', linestyle=':', linewidth=0.5)

        plot_path = args.output_dir / f"adf_{triplet}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved ADF plot to: {plot_path}")
        
    # --- サマリーレポートをファイルに保存 ---
    report_path = args.output_dir / "adf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n" + "ADF Analysis Summary Report".center(70) + "\n" + "="*70 + "\n\n")
        for triplet in sorted(all_reports.keys()):
            f.write(all_reports[triplet] + "\n")
    log(f"Saved full ADF analysis report to: {report_path}")

    # --- CSVファイルを出力 ---
    if all_adf_data_for_csv:
        df = pd.DataFrame(all_adf_data_for_csv)
        csv_path = args.output_dir / "adf_data.csv"
        df.to_csv(csv_path, index=False)
        log(f"Saved ADF data for summarization to: {csv_path}")

if __name__ == '__main__':
    main()