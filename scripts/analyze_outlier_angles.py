#!/usr/bin/env python3
"""
scripts/analyze_angles.py

outliers.csv で特定された外れ値原子の結合角分布を計算し、
訓練データの典型的な原子の分布と比較・可視化することで、
3体相関（角度）におけるデータセット間の差異を分析する。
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

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config
from scripts.analyze_environment import get_local_environment # 既存の関数を再利用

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

def get_bond_angles(R, cell, center_atom_idx, neighbor_indices):
    """中心原子周りの結合角を計算する"""
    angles = []
    center_pos = R[center_atom_idx]
    
    if len(neighbor_indices) < 2:
        return angles

    # 隣接原子の座標ベクトルを計算（最小イメージ規則を適用）
    neighbor_vectors = []
    for neighbor_idx in neighbor_indices:
        diff = R[neighbor_idx] - center_pos
        diff = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
        neighbor_vectors.append(diff)
    
    # 2つのベクトルペアから角度を計算
    for i, j in combinations(range(len(neighbor_vectors)), 2):
        vec1 = neighbor_vectors[i]
        vec2 = neighbor_vectors[j]
        
        cos_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0) # 数値誤差対策
        angle = np.arccos(cos_angle) * 180.0 / np.pi
        angles.append(angle)
        
    return angles

def main():
    parser = argparse.ArgumentParser(description="Analyze and compare bond angle distributions for outlier atoms.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True,
                        help="Path to the experiment's checkpoint directory containing outliers.csv.")
    parser.add_argument('--n-bins', type=int, default=90,
                        help="Number of bins for the angle histogram (0-180 degrees).")
    args = parser.parse_args()

    outliers_csv_path = args.checkpoint_dir / "outliers.csv"
    if not outliers_csv_path.exists():
        log(f"Error: outliers.csv not found in '{args.checkpoint_dir}'.", level="ERROR")
        sys.exit(1)

    output_dir = args.checkpoint_dir / "angle_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- configから設定を読み込む ---
    config_path = args.checkpoint_dir / "config_used.json"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        R_CUT = config_data.get('R_CUT', 7.0)
        PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
        Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}
    else:
        log("Error: config_used.json not found.", level="ERROR")
        sys.exit(1)

    df_outliers = pd.read_csv(outliers_csv_path)
    
    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    if not splits_json_path.exists():
        log(f"Error: splits.json not found at '{splits_json_path}'.", level="ERROR")
        sys.exit(1)
    with open(splits_json_path, 'r') as f:
        splits_data = json.load(f)
    train_files = splits_data.get('train', [])

    log(f"Analyzing bond angle distributions for {len(df_outliers)} outlier atoms...")

    for i, outlier in df_outliers.iterrows():
        outlier_file = PROCESSED_DATA_DIR / outlier['file']
        outlier_atom_index = outlier['atom_index']
        outlier_species = outlier['species']

        # --- 外れ値原子の角度分布を計算 ---
        outlier_angles = []
        if outlier_file.exists():
            data = np.load(outlier_file)
            R, Z, cell = data['R'], data['Z'], data['cell']
            
            # get_local_environmentを使い、隣接原子インデックスを取得
            _, neighbor_distances = get_local_environment(R, Z, cell, outlier_atom_index, R_CUT, Z2ELEMENT)
            
            # get_local_environmentはインデックスを返さないので、再計算
            neighbor_indices = []
            for atom_idx in range(len(R)):
                if atom_idx == outlier_atom_index: continue
                diff = R[atom_idx] - R[outlier_atom_index]
                diff_mic = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                if np.linalg.norm(diff_mic) < R_CUT:
                    neighbor_indices.append(atom_idx)

            outlier_angles = get_bond_angles(R, cell, outlier_atom_index, neighbor_indices)
        else:
            log(f"Warning: Could not find npz file for outlier: {outlier_file}", level="WARN")
            continue

        # --- 訓練データの典型的な原子の角度分布を計算 ---
        typical_angles = []
        random.shuffle(train_files)
        for train_file_stem in train_files:
            train_file_path = PROCESSED_DATA_DIR / f"{train_file_stem}.npz"
            if not train_file_path.exists(): continue
            
            data = np.load(train_file_path)
            R, Z, cell = data['R'], data['Z'], data['cell']
            
            indices_of_same_species = [idx for idx, z in enumerate(Z) if Z2ELEMENT.get(int(z)) == outlier_species]
            
            if indices_of_same_species:
                typical_atom_index = random.choice(indices_of_same_species)
                
                neighbor_indices = []
                for atom_idx in range(len(R)):
                    if atom_idx == typical_atom_index: continue
                    diff = R[atom_idx] - R[typical_atom_index]
                    diff_mic = diff - cell @ np.round(np.linalg.inv(cell) @ diff)
                    if np.linalg.norm(diff_mic) < R_CUT:
                        neighbor_indices.append(atom_idx)
                
                typical_angles = get_bond_angles(R, cell, typical_atom_index, neighbor_indices)
                break
        
        # --- プロット ---
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.hist(outlier_angles, bins=args.n_bins, range=(0, 180), density=True, 
                alpha=0.7, label=f'Outlier Atom (Test set)', color='red')
        ax.hist(typical_angles, bins=args.n_bins, range=(0, 180), density=True,
                alpha=0.7, label=f'Typical Atom (Train set)', color='blue')
        
        ax.set_title(f"Bond Angle Distribution around {outlier_species} atom\nOutlier: {outlier['file']} (idx {outlier_atom_index})")
        ax.set_xlabel("Angle (degrees)")
        ax.set_ylabel("Probability Density")
        ax.legend()
        
        plot_path = output_dir / f"angle_dist_outlier_{i+1}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        log(f"Saved angle distribution plot to: {plot_path}")

if __name__ == '__main__':
    main()