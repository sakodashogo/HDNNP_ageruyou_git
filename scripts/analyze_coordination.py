#!/usr/bin/env python3
"""
scripts/analyze_coordination.py

訓練データとテストデータについて、原子ごとの配位構造を統計的に比較・分析する。
- 原子種ごとの配位数 (Coordination Number) の分布を比較
- 中心原子種ごとに、周囲の配位原子種の構成比を比較
- 結果をヒストグラム、積み上げ棒グラフ、サマリーレポートとして出力
"""
import sys
import json
from pathlib import Path
import numpy as np
import argparse
import pandas as pd
from tqdm import tqdm
from collections import Counter
import matplotlib.pyplot as plt
from itertools import product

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

def get_all_coordination_data(file_list, processed_dir, r_cut, z2element, species_list):
    """
    データセット全体の各原子について、配位数と配位原子種の情報を収集する。
    Returns:
        Dict[str, Dict]: {
            'species_A': {'cn': [12, 11, ...], 'ligands': [Counter({'B':8, 'A':4}), ...]}, ...
        }
    """
    coordination_data = {sp: {'cn': [], 'ligands': []} for sp in species_list}

    for file_stem in tqdm(file_list, desc="Analyzing coordination environments"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            continue
        
        data = np.load(npz_path)
        R, Z, cell = data['R'], data['Z'], data['cell']
        
        for i in range(len(R)):
            center_species = z2element.get(int(Z[i]))
            if not center_species: continue

            center_pos = R[i]
            ligand_species = []
            for j in range(len(R)):
                if i == j: continue
                diff = R[j] - center_pos
                diff_mic = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                if np.linalg.norm(diff_mic) < r_cut:
                    ligand_sp = z2element.get(int(Z[j]))
                    if ligand_sp:
                        ligand_species.append(ligand_sp)
            
            coordination_data[center_species]['cn'].append(len(ligand_species))
            coordination_data[center_species]['ligands'].append(Counter(ligand_species))
            
    return coordination_data

def plot_cn_distribution(ax, train_cn, test_cn, species):
    """配位数分布のヒストグラムをプロットする"""
    if not train_cn and not test_cn:
        ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        ax.set_title(f"Coordination Number (CN) for {species}")
        return

    all_cn = train_cn + test_cn
    bins = np.arange(min(all_cn) - 0.5, max(all_cn) + 1.5, 1)

    ax.hist(train_cn, bins=bins, density=True, alpha=0.7, label=f'Train (N={len(train_cn)})', color='blue')
    ax.hist(test_cn, bins=bins, density=True, alpha=0.7, label=f'Test (N={len(test_cn)})', color='red')
    
    mean_cn_train = np.mean(train_cn) if train_cn else 0
    mean_cn_test = np.mean(test_cn) if test_cn else 0
    
    ax.axvline(mean_cn_train, color='blue', linestyle='--', label=f'Train Mean: {mean_cn_train:.2f}')
    ax.axvline(mean_cn_test, color='red', linestyle='--', label=f'Test Mean: {mean_cn_test:.2f}')
    
    ax.set_title(f"Coordination Number (CN) for {species}")
    ax.set_xlabel("Coordination Number")
    ax.set_ylabel("Probability Density")
    ax.legend()
    ax.grid(True, which='both', linestyle='--', alpha=0.6)

def plot_ligand_composition(ax, train_ligands, test_ligands, center_species, all_species, colors):
    """配位原子種構成の積み上げ棒グラフをプロットする"""
    if not train_ligands and not test_ligands:
        ax.text(0.5, 0.5, "No Data", ha='center', va='center')
        ax.set_title(f"Ligand Composition around {center_species}")
        return

    labels = ['Train', 'Test']
    data_to_plot = {sp: [0, 0] for sp in all_species}

    total_ligands_train = 0
    for counter in train_ligands:
        for sp, count in counter.items():
            data_to_plot[sp][0] += count
            total_ligands_train += count
    
    total_ligands_test = 0
    for counter in test_ligands:
        for sp, count in counter.items():
            data_to_plot[sp][1] += count
            total_ligands_test += count

    # Normalize to percentages
    if total_ligands_train > 0:
        for sp in all_species: data_to_plot[sp][0] /= total_ligands_train / 100
    if total_ligands_test > 0:
        for sp in all_species: data_to_plot[sp][1] /= total_ligands_test / 100
        
    bottom = np.zeros(2)
    for sp in all_species:
        ax.bar(labels, data_to_plot[sp], bottom=bottom, label=sp, color=colors.get(sp, 'grey'))
        bottom += data_to_plot[sp]

    ax.set_title(f"Ligand Composition around {center_species}")
    ax.set_ylabel("Composition (%)")
    ax.legend(title="Ligand Species")
    ax.set_ylim(0, 100)

def main():
    parser = argparse.ArgumentParser(description="Analyze and compare coordination environments statistically.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory.")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "coordination_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Load Config and Splits ---
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        sys.exit(log(f"Error: config_used.json not found in '{args.checkpoint_dir}'.", level="ERROR"))
    with open(config_path, 'r') as f:
        config_data = json.load(f)

    R_CUT = config_data.get('R_CUT', 7.0)
    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}
    SPECIES = config_data.get('SPECIES', [])
    
    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        sys.exit(log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR"))
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)
    train_files = splits_data.get('train', [])
    test_files = splits_data.get('test', [])

    # --- Data Collection ---
    log(f"Analyzing coordination environments with R_CUT = {R_CUT:.1f} Å")
    train_coord_data = get_all_coordination_data(train_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT, SPECIES)
    test_coord_data = get_all_coordination_data(test_files, PROCESSED_DATA_DIR, R_CUT, Z2ELEMENT, SPECIES)
    
    # --- Plotting ---
    log("Generating comparison plots...")
    species_colors = plt.get_cmap('viridis', len(SPECIES))
    color_map = {sp: species_colors(i) for i, sp in enumerate(SPECIES)}

    # Plot CN Distribution
    n_species = len(SPECIES)
    fig_cn, axes_cn = plt.subplots(1, n_species, figsize=(6 * n_species, 5), sharey=True)
    if n_species == 1: axes_cn = [axes_cn]
    for i, sp in enumerate(SPECIES):
        plot_cn_distribution(axes_cn[i], train_coord_data[sp]['cn'], test_coord_data[sp]['cn'], sp)
    fig_cn.suptitle("Coordination Number (CN) Distribution Comparison", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_dir / "coordination_number_distribution.png", dpi=300)
    plt.close(fig_cn)

    # Plot Ligand Composition
    fig_ligand, axes_ligand = plt.subplots(1, n_species, figsize=(5 * n_species, 6), sharey=True)
    if n_species == 1: axes_ligand = [axes_ligand]
    for i, sp in enumerate(SPECIES):
        plot_ligand_composition(axes_ligand[i], train_coord_data[sp]['ligands'], test_coord_data[sp]['ligands'], sp, SPECIES, color_map)
    fig_ligand.suptitle("Ligand Species Composition Comparison", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_dir / "ligand_composition.png", dpi=300)
    plt.close(fig_ligand)

    # --- Summary Report ---
    log("Generating summary report...")
    report_path = output_dir / "coordination_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n" + "Coordination Analysis Summary Report".center(70) + "\n" + "="*70 + "\n\n")
        for sp in SPECIES:
            f.write(f"--- Analysis for Center Atom: {sp} ---\n")
            # CN Stats
            train_cn = train_coord_data[sp]['cn']
            test_cn = test_coord_data[sp]['cn']
            f.write("Coordination Number (CN) Statistics:\n")
            f.write(f"  Train: N={len(train_cn)}, Mean={np.mean(train_cn):.2f}, Std={np.std(train_cn):.2f}, Min={np.min(train_cn) if train_cn else 'N/A'}, Max={np.max(train_cn) if train_cn else 'N/A'}\n")
            f.write(f"  Test:  N={len(test_cn)}, Mean={np.mean(test_cn):.2f}, Std={np.std(test_cn):.2f}, Min={np.min(test_cn) if test_cn else 'N/A'}, Max={np.max(test_cn) if test_cn else 'N/A'}\n\n")
            
            # Ligand Stats
            train_ligands_flat = [lig for counter in train_coord_data[sp]['ligands'] for lig in counter.elements()]
            test_ligands_flat = [lig for counter in test_coord_data[sp]['ligands'] for lig in counter.elements()]
            train_counts = Counter(train_ligands_flat)
            test_counts = Counter(test_ligands_flat)
            total_train = sum(train_counts.values())
            total_test = sum(test_counts.values())
            
            f.write("Average Ligand Composition:\n")
            f.write(f"{'Species':<10} | {'Train (%)':<15} | {'Test (%)':<15}\n")
            f.write("-" * 45 + "\n")
            for ligand_sp in SPECIES:
                train_perc = (train_counts[ligand_sp] / total_train * 100) if total_train > 0 else 0
                test_perc = (test_counts[ligand_sp] / total_test * 100) if total_test > 0 else 0
                f.write(f"{ligand_sp:<10} | {train_perc:14.2f} | {test_perc:14.2f}\n")
            f.write("\n\n")

    log(f"Coordination analysis completed. Plots and summary saved in: {output_dir}")

if __name__ == '__main__':
    main()