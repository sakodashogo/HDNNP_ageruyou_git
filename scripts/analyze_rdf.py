#!/usr/bin/env python3
"""
scripts/analyze_rdf.py

訓練データとテストデータの動径分布関数 (RDF) を原子種のペアごとに計算し、
分布を比較・可視化することで、データセット間の統計的な構造の違いを分析する。
さらに、訓練データに不足している可能性のある距離範囲を特定し、レポートを出力する。
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
import matplotlib.pyplot as plt
from itertools import combinations_with_replacement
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

def get_distances_from_files(file_list, processed_dir, z2element):
    """指定されたファイルリストから、原子ペアごとの距離リストを計算する"""
    distances_by_pair = {}
    
    for file_stem in tqdm(file_list, desc="Calculating distances"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        N_atoms = R.shape[0]
        
        # 最小イメージ規則を考慮した距離計算
        dist_matrix = np.zeros((N_atoms, N_atoms))
        for i in range(N_atoms):
            for j in range(i + 1, N_atoms):
                diff = R[j] - R[i]
                diff = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                dist_matrix[i, j] = np.linalg.norm(diff)

        # 原子ペアごとに距離を格納
        for i in range(N_atoms):
            for j in range(i + 1, N_atoms):
                species1 = z2element.get(int(Z[i]))
                species2 = z2element.get(int(Z[j]))
                
                if species1 is None or species2 is None: continue
                
                # ペア名の順序を統一 (e.g., Al-Pt と Pt-Al は同じ)
                pair_name = "-".join(sorted([species1, species2]))
                
                if pair_name not in distances_by_pair:
                    distances_by_pair[pair_name] = []
                
                distances_by_pair[pair_name].append(dist_matrix[i, j])

    return distances_by_pair

def analyze_and_report_lacking_data(
    bin_edges, hist_train, hist_test, pair, threshold=0.01 # r_bins を bin_edges に変更
):
    """
    正規化されたヒストグラムを比較し、訓練データに不足している領域を特定して文字列を返す。
    """
    diff = hist_test - hist_train
    lacking_indices = np.where((diff > threshold) & (hist_test > hist_train))[0]

    if lacking_indices.size == 0:
        return ""

    report_lines = [f"  - {pair}:"]
    
    for idx in lacking_indices:
        # bin_edges を使って範囲を正しく取得
        r_start = bin_edges[idx]
        r_end = bin_edges[idx+1]
        report_lines.append(
            f"    - Distance Range [{r_start:.2f} - {r_end:.2f} Å]: "
            f"Test data is {diff[idx]*100:.2f}% more frequent."
        )
    return "\n".join(report_lines)

def main():
    parser = argparse.ArgumentParser(description="Analyze and compare Radial Distribution Functions (RDFs).")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--r-max', type=float, default=5.9,
                        help="Maximum distance for RDF calculation.")
    parser.add_argument('--n-bins', type=int, default=200,
                        help="Number of bins for the RDF histogram.")
    parser.add_argument('--diff-threshold', type=float, default=0.005,
                        help="Threshold for highlighting significant differences in distributions (default: 0.005 = 0.5%%).")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "rdf_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- configから設定を読み込む ---
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        log("Error: config_used.json not found.", level="ERROR")
        sys.exit(1)
        
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}
    SPECIES = config_data.get('SPECIES', [])

    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR")
        sys.exit(1)
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)

    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    log("Calculating distances for the training set...")
    train_distances = get_distances_from_files(train_files, PROCESSED_DATA_DIR, Z2ELEMENT)
    
    log("Calculating distances for the test set...")
    test_distances = get_distances_from_files(test_files, PROCESSED_DATA_DIR, Z2ELEMENT)

    # --- RDFの計算とプロット ---
    all_pairs = sorted(list(set(train_distances.keys()) | set(test_distances.keys())))
    
    lacking_data_report = []

    for pair in all_pairs:
        log(f"Analyzing and plotting RDF for pair: {pair}")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        # Create a figure with two subplots, sharing the x-axis
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, 
                                 gridspec_kw={'height_ratios': [2, 1]})

        # --- Top Plot: Original RDFs ---
        # 訓練データのRDF
        train_dist_list = train_distances.get(pair, [])
        if train_dist_list:
            hist_train, bin_edges = np.histogram(train_dist_list, bins=args.n_bins, range=(0, args.r_max), density=True)
            r_coords = (bin_edges[:-1] + bin_edges[1:]) / 2
            axes[0].plot(r_coords, hist_train, label=f'Train ({len(train_dist_list)} pairs)', color='blue', alpha=0.8)
        else:
            hist_train = np.zeros(args.n_bins)
            bin_edges = np.linspace(0, args.r_max, args.n_bins + 1)
            r_coords = (bin_edges[:-1] + bin_edges[1:]) / 2

        # テストデータのRDF
        test_dist_list = test_distances.get(pair, [])
        if test_dist_list:
            hist_test, _ = np.histogram(test_dist_list, bins=args.n_bins, range=(0, args.r_max), density=True)
            axes[0].plot(r_coords, hist_test, label=f'Test ({len(test_dist_list)} pairs)', color='red', linestyle='--', alpha=0.8)
        else:
            hist_test = np.zeros(args.n_bins)
        
        axes[0].set_ylabel('g(r) (normalized counts)', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, which='both', linestyle='-', linewidth=0.5)

        # --- Bottom Plot: Difference (Test - Train) ---
        diff = hist_test - hist_train
        bar_width = r_coords[1] - r_coords[0] if len(r_coords) > 1 else 1.0
        axes[1].bar(r_coords, diff, width=bar_width, color='green', alpha=0.7)
        axes[1].axhline(0, color='grey', linestyle='--', linewidth=1)
        axes[1].set_xlabel('Distance (Å)', fontsize=12)
        axes[1].set_ylabel('Difference')
        axes[1].grid(True, which='both', linestyle='-', linewidth=0.5)

        # --- Overall Figure Settings ---
        fig.suptitle(f'Radial Distribution Function (RDF) for {pair}', fontsize=16, fontweight='bold')
        if train_dist_list or test_dist_list:
            axes[0].set_xlim(0, args.r_max)
            axes[1].set_xlim(0, args.r_max)
        fig.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle
        
        # 不足データの分析とレポート作成 (bin_edges を渡すように修正)
        report_text = analyze_and_report_lacking_data(bin_edges, hist_train, hist_test, pair, args.diff_threshold)
        if report_text:
            lacking_data_report.append(report_text)


        plot_path = output_dir / f"rdf_{pair}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved RDF plot to: {plot_path}")

    # --- レポートをファイルに保存 ---
    if lacking_data_report:
        report_path = output_dir / "lacking_distances_summary.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Summary of Potentially Lacking Distance Data in Training Set\n")
            f.write("="*60 + "\n")
            f.write("This report highlights distance ranges where the test set has a significantly higher\n")
            f.write("density of atom pairs compared to the training set. These might be candidate\n")
            f.write("structures to add to improve model accuracy.\n")
            f.write("="*60 + "\n\n")
            for report_section in lacking_data_report:
                f.write(report_section + "\n\n")
        log(f"{BOLD}{YELLOW}Lacking distance data summary saved to: {report_path}{RESET}")
    else:
        log("No significant lacking distance data was detected based on the threshold.", level="INFO")


if __name__ == '__main__':
    main()