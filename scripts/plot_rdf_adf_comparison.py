#!/usr/bin/env python3
"""
scripts/plot_rdf_adf_comparison.py

訓練データとテストデータの動径分布関数 (RDF) および角度分布関数 (ADF) を詳細に比較・分析する。
- ピーク検出 (位置, 高さ, 半値全幅)
- 分布全体の乖離度をスコア化
- ADFにおける特徴的な角度での強度比較
- ★★★ 訓練データに不足している距離・角度範囲の総合サマリーレポートを出力 ★★★
"""
import sys
import json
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

def analyze_peaks(hist, coords, label, peak_height_threshold=0.1):
    """ヒストグラムからピークを検出し、その情報を整形して返す"""
    if np.max(hist) <= 0:
        return f"  - {label}: No significant peaks found.\n", []

    height_threshold_val = np.max(hist) * peak_height_threshold
    peaks, properties = find_peaks(hist, height=height_threshold_val, distance=5)

    if peaks.size == 0:
        return f"  - {label}: No significant peaks found.\n", []

    widths, _, _, _ = peak_widths(hist, peaks, rel_height=0.5)
    # 座標単位に変換
    width_in_coords = widths * (coords[1] - coords[0])

    sorted_indices = np.argsort(properties['peak_heights'])[::-1]

    report_lines = [f"  - {label} Peaks (Top 5 sorted by height):"]
    peak_info_for_plot = []

    for i in sorted_indices[:5]:
        peak_idx = peaks[i]
        peak_pos = coords[peak_idx]
        peak_height = properties['peak_heights'][i]
        fwhm = width_in_coords[np.where(sorted_indices == i)[0][0]]
        report_lines.append(
            f"    - Pos: {peak_pos:<6.3f}, Height: {peak_height:<6.3f}, FWHM: {fwhm:.3f}"
        )
        peak_info_for_plot.append((peak_pos, peak_height))

    return "\n".join(report_lines) + "\n", peak_info_for_plot

def analyze_lacking_data(bin_edges, hist_train, hist_test, pair_or_triplet_name, threshold):
    """訓練データに不足している領域を特定し、構造化されたデータとレポート文字列を返す"""
    diff = hist_test - hist_train
    lacking_indices = np.where((diff > threshold) & (hist_test > hist_train))[0]

    if lacking_indices.size == 0:
        return [], "" # 構造化データとレポート文字列の両方を返す

    lacking_ranges_structured = []
    report_lines = ["  - Lacking Ranges in Training Data (sorted by difference):"]

    for idx in lacking_indices:
        r_start, r_end = bin_edges[idx], bin_edges[idx + 1]
        diff_val = diff[idx]
        lacking_ranges_structured.append({
            "name": pair_or_triplet_name,
            "start": r_start,
            "end": r_end,
            "diff": diff_val
        })

    # 差の大きさで降順にソート
    lacking_ranges_structured.sort(key=lambda x: x["diff"], reverse=True)
    
    for item in lacking_ranges_structured:
        report_lines.append(
            f"    - Range [{item['start']:6.2f} - {item['end']:6.2f}]: Test data is {item['diff']*100:5.2f}% more frequent."
        )
    return lacking_ranges_structured, "\n".join(report_lines)


def analyze_characteristic_angles(hist, bin_centers, label):
    """ADFにおいて特徴的な角度付近の強度を分析し、レポートを返す"""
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
    
    for name, angle in characteristic_angles.items():
        idx = np.abs(bin_centers - angle).argmin()
        intensity = hist[idx]
        report_lines.append(f"    - ~{name:<25s}: {intensity:.4f}")
    
    return "\n".join(report_lines) + "\n"


def run_rdf_analysis(args, train_files, test_files, processed_dir, z2element):
    """RDF分析のメインロジック"""
    log("--- Starting RDF Analysis ---")
    output_dir = args.checkpoint_dir / "rdf_advanced_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Calculating distances for the training set...")
    train_distances = get_distances_from_files(train_files, processed_dir, z2element)
    log("Calculating distances for the test set...")
    test_distances = get_distances_from_files(test_files, processed_dir, z2element)

    all_pairs = sorted(list(set(train_distances.keys()) | set(test_distances.keys())))
    
    all_reports = {}
    pair_diff_scores = {}
    all_lacking_rdf_ranges = [] # ★★★ 不足している距離範囲を全て集約するリスト ★★★

    for pair in all_pairs:
        log(f"Analyzing and plotting RDF for pair: {pair}")
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        pair_report = [f"--- RDF Analysis for Pair: {pair} ---"]
        
        # Distributions and Peak Analysis
        dist_list_g1 = train_distances.get(pair, [])
        hist_g1, bin_edges = np.histogram(dist_list_g1, bins=args.n_bins_rdf, range=(0, args.r_max), density=True)
        r_coords = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        peak_report_g1, peaks_g1 = analyze_peaks(hist_g1, r_coords, "Train Data")
        pair_report.append(peak_report_g1)
        axes[0].plot(r_coords, hist_g1, label=f'Train ({len(dist_list_g1)} pairs)', color='blue', alpha=0.8)
        for pos, hgt in peaks_g1:
            axes[0].plot(pos, hgt, 'o', color='blue', markersize=6)

        dist_list_g2 = test_distances.get(pair, [])
        hist_g2, _ = np.histogram(dist_list_g2, bins=bin_edges, density=True)
        peak_report_g2, peaks_g2 = analyze_peaks(hist_g2, r_coords, "Test Data")
        pair_report.append(peak_report_g2)
        axes[0].plot(r_coords, hist_g2, label=f'Test ({len(dist_list_g2)} pairs)', color='red', linestyle='--', alpha=0.8)
        for pos, hgt in peaks_g2:
            axes[0].plot(pos, hgt, 'x', color='red', markersize=8)
        
        # Difference Plot
        diff = hist_g2 - hist_g1
        bar_width = r_coords[1] - r_coords[0] if len(r_coords) > 1 else 1.0
        axes[1].bar(r_coords, diff, width=bar_width, color='green', alpha=0.7)
        
        # Lacking Data Report
        lacking_ranges_structured, lacking_report_str = analyze_lacking_data(bin_edges, hist_g1, hist_g2, pair, args.diff_threshold)
        if lacking_report_str:
            pair_report.append(lacking_report_str)
            all_lacking_rdf_ranges.extend(lacking_ranges_structured) # ★★★ 集約リストに追加 ★★★
        
        # Difference Score
        diff_score = np.sum(np.abs(diff)) * bar_width
        pair_diff_scores[pair] = diff_score
        pair_report.insert(1, f"  - Overall Difference Score: {diff_score:.4f}\n")
        
        # Formatting and Saving
        fig.suptitle(f'RDF Analysis for {pair} (Difference Score: {diff_score:.4f})', fontsize=16, fontweight='bold')
        axes[0].set_ylabel('g(r) (Normalized Counts)'); axes[0].legend(); axes[0].grid(True, which='both', linestyle='--', alpha=0.6)
        axes[1].set_xlabel('Distance (Å)'); axes[1].set_ylabel('Difference (Test - Train)'); axes[1].axhline(0, color='grey', lw=1)
        axes[1].grid(True, which='both', linestyle='--', alpha=0.6)
        plt.xlim(0, args.r_max)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(output_dir / f"rdf_{pair}.png", dpi=300)
        plt.close(fig)
        all_reports[pair] = "\n".join(pair_report)

    # --- Final Summary Report ---
    sorted_pairs = sorted(pair_diff_scores.items(), key=lambda item: item[1], reverse=True)
    report_path = output_dir / "rdf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n" + "RDF Analysis Summary Report".center(80) + "\n" + "="*80 + "\n\n")

        # ★★★ 総合サマリーセクションを追加 ★★★
        f.write("--- Overall Summary of Lacking Distances in Training Data ---\n")
        f.write("Top 20 most significant missing distance ranges across all pairs, sorted by difference.\n\n")
        
        all_lacking_rdf_ranges.sort(key=lambda x: x["diff"], reverse=True)
        
        if not all_lacking_rdf_ranges:
            f.write("No significant lacking distance ranges were detected based on the threshold.\n")
        else:
            f.write(f"{'Rank':<5} | {'Atom Pair':<12} | {'Distance Range (Å)':<25} | {'Difference (%)'}\n")
            f.write("-" * 80 + "\n")
            for i, item in enumerate(all_lacking_rdf_ranges[:20]):
                range_str = f"[{item['start']:.2f} - {item['end']:.2f}]"
                f.write(f"{i+1:<5} | {item['name']:<12} | {range_str:<25} | {item['diff']*100:6.2f}%\n")
        f.write("\n" + "="*80 + "\n\n")
        
        f.write("--- Top 5 Pairs with Largest Difference ---\n")
        for pair, score in sorted_pairs[:5]:
            f.write(f"  - {pair:<10}: {score:.4f}\n")
        f.write("\n" + "="*80 + "\n\n")

        # 個別レポート
        f.write("--- Detailed Analysis per Pair ---\n\n")
        for pair, _ in sorted_pairs:
            f.write(all_reports[pair] + "\n\n")

    log(f"Saved full RDF analysis report to: {report_path}")

def run_adf_analysis(args, train_files, test_files, processed_dir, r_cut, z2element):
    """ADF分析のメインロジック"""
    log("--- Starting ADF Analysis ---")
    output_dir = args.checkpoint_dir / "adf_advanced_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Calculating angles for the training set...")
    train_angles = get_all_angles_from_files(train_files, processed_dir, r_cut, z2element)
    log("Calculating angles for the test set...")
    test_angles = get_all_angles_from_files(test_files, processed_dir, r_cut, z2element)

    all_triplets = sorted(list(set(train_angles.keys()) | set(test_angles.keys())))
    
    all_reports = {}
    triplet_diff_scores = {}
    all_lacking_adf_ranges = [] # ★★★ 不足している角度範囲を全て集約するリスト ★★★

    for triplet in all_triplets:
        log(f"Analyzing and plotting ADF for triplet: {triplet}")
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
        triplet_report = [f"--- ADF Analysis for Triplet: {triplet} ---"]

        # Distributions and Characteristic Angle Analysis
        angle_list_g1 = train_angles.get(triplet, [])
        hist_g1, bin_edges = np.histogram(angle_list_g1, bins=args.n_bins_adf, range=(0, 180), density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        triplet_report.append(analyze_characteristic_angles(hist_g1, bin_centers, "Train Data"))
        axes[0].plot(bin_centers, hist_g1, label=f'Train ({len(angle_list_g1)} angles)', color='blue', alpha=0.8)

        angle_list_g2 = test_angles.get(triplet, [])
        hist_g2, _ = np.histogram(angle_list_g2, bins=bin_edges, density=True)
        triplet_report.append(analyze_characteristic_angles(hist_g2, bin_centers, "Test Data"))
        axes[0].plot(bin_centers, hist_g2, label=f'Test ({len(angle_list_g2)} angles)', color='red', linestyle='--', alpha=0.8)

        # Difference Plot
        diff = hist_g2 - hist_g1
        bar_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 1.0
        axes[1].bar(bin_centers, diff, width=bar_width, color='green', alpha=0.7)

        # Lacking Data Report
        lacking_ranges_structured, lacking_report_str = analyze_lacking_data(bin_edges, hist_g1, hist_g2, triplet, args.diff_threshold)
        if lacking_report_str:
            triplet_report.append(lacking_report_str)
            all_lacking_adf_ranges.extend(lacking_ranges_structured) # ★★★ 集約リストに追加 ★★★

        # Difference Score
        diff_score = np.sum(np.abs(diff)) * bar_width
        triplet_diff_scores[triplet] = diff_score
        triplet_report.insert(1, f"  - Overall Difference Score: {diff_score:.4f}\n")

        # Formatting and Saving
        fig.suptitle(f'ADF Analysis for {triplet} (Difference Score: {diff_score:.4f})', fontsize=16, fontweight='bold')
        axes[0].set_ylabel('Probability Density'); axes[0].legend(); axes[0].grid(True, which='both', linestyle='--', alpha=0.6)
        axes[1].set_xlabel('Angle (degrees)'); axes[1].set_ylabel('Difference (Test - Train)'); axes[1].axhline(0, color='grey', lw=1)
        axes[1].grid(True, which='both', linestyle='--', alpha=0.6)
        plt.xlim(0, 180)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(output_dir / f"adf_{triplet}.png", dpi=300)
        plt.close(fig)
        all_reports[triplet] = "\n".join(triplet_report)

    # --- Final Summary Report ---
    sorted_triplets = sorted(triplet_diff_scores.items(), key=lambda item: item[1], reverse=True)
    report_path = output_dir / "adf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n" + "ADF Analysis Summary Report".center(80) + "\n" + "="*80 + "\n\n")

        # ★★★ 総合サマリーセクションを追加 ★★★
        f.write("--- Overall Summary of Lacking Angles in Training Data ---\n")
        f.write("Top 20 most significant missing angle ranges across all triplets, sorted by difference.\n\n")
        
        all_lacking_adf_ranges.sort(key=lambda x: x["diff"], reverse=True)

        if not all_lacking_adf_ranges:
            f.write("No significant lacking angle ranges were detected based on the threshold.\n")
        else:
            f.write(f"{'Rank':<5} | {'Atom Triplet':<18} | {'Angle Range (deg)':<25} | {'Difference (%)'}\n")
            f.write("-" * 80 + "\n")
            for i, item in enumerate(all_lacking_adf_ranges[:20]):
                range_str = f"[{item['start']:.1f} - {item['end']:.1f}]"
                f.write(f"{i+1:<5} | {item['name']:<18} | {range_str:<25} | {item['diff']*100:6.2f}%\n")
        f.write("\n" + "="*80 + "\n\n")

        f.write("--- Top 5 Triplets with Largest Difference ---\n")
        for triplet, score in sorted_triplets[:5]:
            f.write(f"  - {triplet:<15}: {score:.4f}\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # 個別レポート
        f.write("--- Detailed Analysis per Triplet ---\n\n")
        for triplet, _ in sorted_triplets:
            f.write(all_reports[triplet] + "\n\n")

    log(f"Saved full ADF analysis report to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description="Advanced RDF and ADF Comparison Analysis for HDNNP.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--r-max', type=float, default=5.9, help="Maximum distance for RDF calculation.")
    parser.add_argument('--n-bins-rdf', type=int, default=200, help="Number of bins for the RDF histogram.")
    parser.add_argument('--n-bins-adf', type=int, default=90, help="Number of bins for the ADF histogram.")
    parser.add_argument('--diff-threshold', type=float, default=0.005, help="Threshold for reporting lacking data (0.5%%).")
    args = parser.parse_args()

    # --- Load Config and Splits ---
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        sys.exit(log(f"Error: config_used.json not found in '{args.checkpoint_dir}'.", level="ERROR"))
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    R_CUT_ADF = config_data.get('R_CUT', 7.0)
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}

    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        sys.exit(log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR"))
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)
    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])
    if not train_files or not test_files:
        sys.exit(log("Train or test file list is empty. Aborting.", level="ERROR"))

    # --- Run Analyses ---
    run_rdf_analysis(args, train_files, test_files, PROCESSED_DATA_DIR, Z2ELEMENT)
    run_adf_analysis(args, train_files, test_files, PROCESSED_DATA_DIR, R_CUT_ADF, Z2ELEMENT)

    log("--- All RDF/ADF analyses completed successfully! ---")

if __name__ == '__main__':
    main()