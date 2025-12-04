#!/usr/bin/env python3
"""
scripts/plot_rdf_comparison.py

指定された2つのデータグループの動径分布関数 (RDF) を原子種のペアごとに計算し、
分布とその差分を比較・可視化する。さらに、ピークの比較と不足距離の分析レポートを出力する。
"""
import sys
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from scripts.analyze_rdf import get_distances_from_files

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

def analyze_peaks(hist, r_coords, label):
    """ヒストグラムからピークを検出し、その情報を整形して返す"""
    height_threshold = np.max(hist) * 0.15 if np.max(hist) > 0 else None
    peaks, properties = find_peaks(hist, height=height_threshold, distance=5)
    
    if peaks.size == 0:
        return f"  - {label}: No significant peaks found.\n", []
    
    widths, _, _, _ = peak_widths(hist, peaks, rel_height=0.5)
    sorted_indices = np.argsort(properties['peak_heights'])[::-1]
    
    report_lines = [f"  - {label} Peaks (Top {min(5, len(peaks))} sorted by height):"]
    peak_info_for_plot = []
    
    for i in sorted_indices[:5]:
        peak_idx = peaks[i]
        peak_pos = r_coords[peak_idx]
        peak_height = properties['peak_heights'][i]
        peak_width = widths[i] * (r_coords[1] - r_coords[0])
        report_lines.append(
            f"    - Pos: {peak_pos:<6.3f} Å, Height: {peak_height:<6.3f}, FWHM: {peak_width:.3f} Å"
        )
        peak_info_for_plot.append((peak_pos, peak_height))
        
    return "\n".join(report_lines) + "\n", peak_info_for_plot

def analyze_and_report_lacking_data_sorted(bin_edges, hist_train, hist_test, pair, threshold):
    """不足している距離範囲を計算し、差の大きさでソートしてレポートを返す"""
    diff = hist_test - hist_train
    lacking_indices = np.where((diff > threshold) & (hist_test > hist_train))[0]

    if lacking_indices.size == 0:
        return ""

    lacking_ranges = []
    for idx in lacking_indices:
        r_start = bin_edges[idx]
        r_end = bin_edges[idx + 1]
        diff_val = diff[idx]
        lacking_ranges.append((r_start, r_end, diff_val))
    
    # 差の大きさ(diff_val)で降順にソート
    lacking_ranges.sort(key=lambda x: x[2], reverse=True)

    report_lines = [f"  - Lacking Distance Ranges in Training Data (sorted by difference):"]
    for r_start, r_end, diff_val in lacking_ranges:
        report_lines.append(
            f"    - Range [{r_start:.2f} - {r_end:.2f} Å]: Test data is {diff_val*100:.2f}% more frequent."
        )
    return "\n".join(report_lines)

def main():
    parser = argparse.ArgumentParser(description="Advanced RDF Comparison Analysis for HDNNP.")
    # (引数の定義は変更なし)
    parser.add_argument('--group1-files', type=Path, nargs='+', required=True, help="List of .npz file paths for Group 1 (Train).")
    parser.add_argument('--group2-files', type=Path, nargs='+', required=True, help="List of .npz file paths for Group 2 (Test).")
    parser.add_argument('--output-dir', '-o', type=Path, required=True, help="Directory to save the output plots and reports.")
    parser.add_argument('--r-max', type=float, default=8.0, help="Maximum distance for RDF calculation.")
    parser.add_argument('--n-bins', type=int, default=200, help="Number of bins for the RDF histogram.")
    parser.add_argument('--diff-threshold', type=float, default=0.005, help="Threshold for reporting lacking data (0.5%).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output plots will be saved to: {args.output_dir.resolve()}")

    Z2ELEMENT = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}
    group1_file_stems = [p.stem for p in args.group1_files]
    group2_file_stems = [p.stem for p in args.group2_files]
    processed_dir = args.group1_files[0].parent

    log("Calculating distances for Group 1 (Train)...")
    group1_distances = get_distances_from_files(group1_file_stems, processed_dir, Z2ELEMENT)
    
    log("Calculating distances for Group 2 (Test)...")
    group2_distances = get_distances_from_files(group2_file_stems, processed_dir, Z2ELEMENT)

    all_pairs = sorted(list(set(group1_distances.keys()) | set(group2_distances.keys())))
    
    all_reports = {}
    pair_diff_scores = {}

    for pair in all_pairs:
        log(f"Analyzing and plotting RDF for pair: {pair}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

        pair_report = [f"--- Analysis for Pair: {pair} ---"]
        
        dist_list_g1 = group1_distances.get(pair, [])
        hist_g1, bin_edges = np.histogram(dist_list_g1, bins=args.n_bins, range=(0, args.r_max), density=True)
        r_coords = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        peak_report_g1, peaks_g1 = analyze_peaks(hist_g1, r_coords, "Group 1 (Train)")
        pair_report.append(peak_report_g1)
        if dist_list_g1:
            axes[0].plot(r_coords, hist_g1, label=f'Group 1 (Train) ({len(dist_list_g1)} pairs)', color='blue', alpha=0.8)
            for pos, hgt in peaks_g1:
                axes[0].plot(pos, hgt, 'o', color='blue', markersize=6)

        dist_list_g2 = group2_distances.get(pair, [])
        hist_g2, _ = np.histogram(dist_list_g2, bins=bin_edges, density=True)

        peak_report_g2, peaks_g2 = analyze_peaks(hist_g2, r_coords, "Group 2 (Test)")
        pair_report.append(peak_report_g2)
        if dist_list_g2:
            axes[0].plot(r_coords, hist_g2, label=f'Group 2 (Test) ({len(dist_list_g2)} pairs)', color='red', linestyle='--', alpha=0.8)
            for pos, hgt in peaks_g2:
                axes[0].plot(pos, hgt, 'x', color='red', markersize=8)
        
        axes[0].set_ylabel('g(r) (normalized counts)', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, which='both', linestyle='-', linewidth=0.5)
        axes[0].minorticks_on()
        axes[0].grid(which='minor', linestyle=':', linewidth=0.5)

        diff = hist_g2 - hist_g1
        bar_width = r_coords[1] - r_coords[0] if len(r_coords) > 1 else 1.0
        axes[1].bar(r_coords, diff, width=bar_width, color='green', alpha=0.7)
        axes[1].axhline(0, color='grey', linestyle='--', linewidth=1)
        axes[1].set_xlabel('Distance (Å)', fontsize=12)
        axes[1].set_ylabel('Difference')
        axes[1].grid(True, which='both', linestyle='-', linewidth=0.5)
        
        lacking_report = analyze_and_report_lacking_data_sorted(bin_edges, hist_g1, hist_g2, pair, args.diff_threshold)
        if lacking_report:
            pair_report.append(lacking_report)
        
        # 差の積分値を計算してスコア化
        diff_score = np.sum(np.abs(diff)) * bar_width
        pair_diff_scores[pair] = diff_score
        pair_report.insert(1, f"  - Overall Difference Score: {diff_score:.4f}\n")
        
        fig.suptitle(f'RDF Analysis for {pair} (Difference Score: {diff_score:.4f})', fontsize=16, fontweight='bold')
        axes[0].set_xlim(0, args.r_max)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        
        plt.savefig(args.output_dir / f"rdf_{pair}.png", dpi=300)
        plt.close(fig)
        
        all_reports[pair] = "\n".join(pair_report)

    # 差が大きい順にペアをソート
    sorted_pairs = sorted(pair_diff_scores.items(), key=lambda item: item[1], reverse=True)
    
    report_path = args.output_dir / "rdf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("                  RDF Analysis Summary Report\n")
        f.write("="*70 + "\n\n")
        
        f.write("--- Top 5 Pairs with Largest Difference ---\n")
        for pair, score in sorted_pairs[:5]:
            f.write(f"  1. {pair:<10}: {score:.4f}\n")
        f.write("\n" + "="*70 + "\n\n")

        for pair, score in sorted_pairs:
            f.write(all_reports[pair] + "\n\n")
            
    log(f"Saved full RDF analysis report to: {report_path}")

if __name__ == '__main__':
    main()