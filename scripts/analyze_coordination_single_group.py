#!/usr/bin/env python3
"""
scripts/analyze_coordination_single_group.py

単一のデータグループについて、原子ごとの配位構造を統計的に分析する。
- 原子種ごとの配位数 (Coordination Number) の分布
- 中心原子種ごとに、周囲の配位原子種の構成比
- 結果をサマリーレポートとして出力
"""
import sys
from pathlib import Path
import numpy as np
import argparse
from tqdm import tqdm
from collections import Counter
import json
import pandas as pd # pandasをインポート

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
    """
    coordination_data = {sp: {'cn': [], 'ligands': []} for sp in species_list}

    for file_stem in tqdm(file_list, desc="Analyzing coordination environments"):
        npz_path = processed_dir / f"{file_stem}.npz"
        if not npz_path.exists():
            log(f"File not found, skipping: {npz_path}", level="WARN")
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

def main():
    parser = argparse.ArgumentParser(description="Analyze coordination environments for a single data group.")
    parser.add_argument('--files', type=Path, nargs='+', required=True,
                        help="List of .npz file paths for the data group.")
    parser.add_argument('--output-dir', '-o', type=Path, required=True,
                        help="Directory to save the output report.")
    parser.add_argument('--r-cut', type=float, default=hdnnp_config.R_CUT,
                        help=f"Cutoff radius for neighbor search (default: {hdnnp_config.R_CUT}).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Configから設定を読み込む ---
    Z2ELEMENT = {int(k): v for k, v in hdnnp_config.Z2ELEMENT.items()}
    SPECIES = hdnnp_config.SPECIES
    
    file_stems = [p.stem for p in args.files]
    processed_dir = args.files[0].parent

    # --- データ収集 ---
    log(f"Analyzing coordination environments with R_CUT = {args.r_cut:.1f} Å")
    coord_data = get_all_coordination_data(file_stems, processed_dir, args.r_cut, Z2ELEMENT, SPECIES)
    
    all_coord_data_for_csv = []

    # --- サマリーレポートの生成 ---
    log("Generating summary report...")
    report_path = args.output_dir / "coordination_analysis_summary.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n" + "Coordination Analysis Summary Report".center(70) + "\n" + "="*70 + "\n\n")
        for sp in SPECIES:
            f.write(f"--- Analysis for Center Atom: {sp} ---\n")
            cn_stats = coord_data[sp]['cn']
            
            csv_row = {'center_atom': sp}

            if not cn_stats:
                f.write("  No data found for this species.\n\n")
                csv_row['mean_cn'] = np.nan
            else:
                mean_cn = np.mean(cn_stats)
                csv_row['mean_cn'] = mean_cn
                f.write("Coordination Number (CN) Statistics:\n")
                f.write(f"  - Count: {len(cn_stats)}\n")
                f.write(f"  - Mean : {mean_cn:.2f}\n")
                f.write(f"  - Std  : {np.std(cn_stats):.2f}\n")
                f.write(f"  - Min  : {np.min(cn_stats)}\n")
                f.write(f"  - Max  : {np.max(cn_stats)}\n\n")
            
            # Ligand Stats
            ligands_flat = [lig for counter in coord_data[sp]['ligands'] for lig in counter.elements()]
            ligand_counts = Counter(ligands_flat)
            total_ligands = sum(ligand_counts.values())
            
            f.write("Average Ligand Composition:\n")
            f.write(f"{'Species':<10} | {'Count':<10} | {'Percentage (%)':<15}\n")
            f.write("-" * 45 + "\n")
            if total_ligands > 0:
                for ligand_sp in sorted(ligand_counts.keys()):
                    count = ligand_counts[ligand_sp]
                    percentage = (count / total_ligands * 100)
                    csv_row[f"ligand_{ligand_sp}_perc"] = percentage
                    f.write(f"{ligand_sp:<10} | {count:<10} | {percentage:14.2f}\n")
            f.write("\n\n")
            all_coord_data_for_csv.append(csv_row)

    log(f"Coordination analysis completed. Summary saved in: {report_path}")

    # --- CSVファイルを出力 ---
    if all_coord_data_for_csv:
        df = pd.DataFrame(all_coord_data_for_csv)
        csv_path = args.output_dir / "coordination_data.csv"
        df.to_csv(csv_path, index=False)
        log(f"Saved coordination data for summarization to: {csv_path}")


if __name__ == '__main__':
    main()