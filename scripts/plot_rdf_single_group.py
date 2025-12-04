#!/usr/bin/env python3
"""
scripts/plot_rdf_single_group.py

指定された単一データグループの動径分布関数 (RDF) を原子種のペアごとに計算し、
可視化するスクリプト。ピーク分析を含む詳細レポートも出力する。
"""
import sys
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.signal import find_peaks, peak_widths
import pandas as pd  # pandasをインポート

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from scripts.analyze_rdf import get_distances_from_files # 既存の関数を再利用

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
        return f"  - {label}: No significant peaks found.\n", [], []

    height_threshold_val = np.max(hist) * peak_height_threshold
    peaks, properties = find_peaks(hist, height=height_threshold_val, distance=5)

    if peaks.size == 0:
        return f"  - {label}: No significant peaks found.\n", [], []

    widths, _, _, _ = peak_widths(hist, peaks, rel_height=0.5)
    width_in_coords = widths * (coords[1] - coords[0])
    sorted_indices = np.argsort(properties['peak_heights'])[::-1]

    report_lines = [f"  - {label} Peaks (Top 5 sorted by height):"]
    peak_info_for_plot = []
    peak_data_for_csv = []

    for i in sorted_indices[:5]:
        peak_idx = peaks[i]
        peak_pos = coords[peak_idx]
        peak_height = properties['peak_heights'][i]
        fwhm_idx = np.where(sorted_indices == i)[0][0]
        fwhm = width_in_coords[fwhm_idx]
        report_lines.append(
            f"    - Pos: {peak_pos:<6.3f} Å, Height: {peak_height:<6.3f}, FWHM: {fwhm:.3f} Å"
        )
        peak_info_for_plot.append((peak_pos, peak_height))
        # CSV用のデータを辞書として保存
        if i == sorted_indices[0]: # 最も高いピークのみを保存
            peak_data_for_csv.append({
                'peak_pos': peak_pos,
                'peak_hgt': peak_height,
                'peak_fwhm': fwhm
            })


    return "\n".join(report_lines) + "\n", peak_info_for_plot, peak_data_for_csv

def main():
    parser = argparse.ArgumentParser(description="Generate Radial Distribution Functions (RDFs) for a single data group.")
    parser.add_argument('--files', type=Path, nargs='+', required=True,
                        help="List of .npz file paths for the data group.")
    parser.add_argument('--output-dir', '-o', type=Path, required=True,
                        help="Directory to save the output plots and report.")
    parser.add_argument('--r-max', type=float, default=8.0,
                        help="Maximum distance for RDF calculation.")
    parser.add_argument('--n-bins', type=int, default=200,
                        help="Number of bins for the RDF histogram.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output will be saved to: {args.output_dir.resolve()}")

    Z2ELEMENT = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}
    file_stems = [p.stem for p in args.files]
    processed_dir = args.files[0].parent

    log("Calculating distances for the data group...")
    distances = get_distances_from_files(file_stems, processed_dir, Z2ELEMENT)
    
    all_pairs = sorted(list(distances.keys()))
    all_reports = {}
    all_rdf_data_for_csv = [] # 全ペアのCSV用データを集めるリスト

    for pair in all_pairs:
        log(f"Analyzing and plotting RDF for pair: {pair}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        dist_list = distances.get(pair, [])
        if not dist_list:
            all_reports[pair] = f"--- RDF Analysis for Pair: {pair} ---\n  - No data found.\n"
            plt.close(fig)
            continue
            
        hist, bin_edges = np.histogram(dist_list, bins=args.n_bins, range=(0, args.r_max), density=True)
        r_coords = (bin_edges[:-1] + bin_edges[1:]) / 2
        ax.plot(r_coords, hist, label=f'Data Group ({len(dist_list)} pairs)', color='royalblue', alpha=0.8)
        
        # ピーク分析
        peak_report, peaks_for_plot, peak_data_for_csv = analyze_peaks(hist, r_coords, "Data Group")
        all_reports[pair] = f"--- RDF Analysis for Pair: {pair} ---\n{peak_report}"
        
        # CSV用データにペア情報を追加してリストに格納
        if peak_data_for_csv:
            # 最初の（最も高い）ピークの情報のみ取得
            peak_data = peak_data_for_csv[0]
            peak_data['pair'] = pair
            all_rdf_data_for_csv.append(peak_data)

        for pos, hgt in peaks_for_plot:
            ax.plot(pos, hgt, 'o', color='crimson', markersize=6)
            ax.text(pos, hgt, f' {pos:.2f} Å', verticalalignment='bottom')

        ax.set_xlabel('Distance (Å)', fontsize=12)
        ax.set_ylabel('g(r) (normalized counts)', fontsize=12)
        ax.set_title(f'Radial Distribution Function (RDF) for {pair}', fontsize=16, fontweight='bold')
        ax.legend()
        ax.set_xlim(0, args.r_max)
        
        ax.grid(True, which='major', linestyle='-', linewidth=0.5)
        ax.minorticks_on()
        ax.grid(True, which='minor', linestyle=':', linewidth=0.5)
        
        fig.tight_layout()
        plot_path = args.output_dir / f"rdf_{pair}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved RDF plot to: {plot_path}")

    # --- サマリーレポートをファイルに保存 ---
    report_path = args.output_dir / "rdf_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n" + "RDF Analysis Summary Report".center(70) + "\n" + "="*70 + "\n\n")
        for pair in sorted(all_reports.keys()):
            f.write(all_reports[pair] + "\n")
    log(f"Saved full RDF analysis report to: {report_path}")

    # --- CSVファイルを出力 ---
    if all_rdf_data_for_csv:
        df = pd.DataFrame(all_rdf_data_for_csv)
        csv_path = args.output_dir / "rdf_data.csv"
        df.to_csv(csv_path, index=False)
        log(f"Saved RDF data for summarization to: {csv_path}")

if __name__ == '__main__':
    main()