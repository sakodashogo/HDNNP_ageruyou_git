#!/usr/bin/env python3
"""
scripts/analyze_descriptors_detailed.py

訓練データとテストデータの記述子（対称性関数）空間の分布を主成分分析（PCA）で比較・可視化する。
さらに、訓練データの分布から大きく外れた「外挿原子」をテストデータから特定し、
それらの原子の局所環境を逆解析してレポートする。
"""
import sys
import json
from pathlib import Path
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp.data_loader import get_dataloader
from hdnnp.symmetry_calculator import SymmetryCalculator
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

def get_all_descriptors_with_metadata(dataloader, sym_calc, device, z2element):
    """
    データローダーから全原子の記述子、原子種、およびファイル名とインデックスのメタデータを取得する。
    """
    all_descriptors, all_species, all_metadata = [], [], []
    log(f"Calculating descriptors for {len(dataloader.dataset)} structures...")
    
    with torch.no_grad():
        for i, data in enumerate(tqdm(dataloader, desc="Calculating descriptors")):
            R, Z, cell, n_atoms_batch = data['R'].to(device), data['Z'].to(device), data['cell'].to(device), data['N_atoms']
            file_stems = dataloader.dataset.file_list[i*dataloader.batch_size : (i+1)*dataloader.batch_size]
            
            for j in range(len(R)):
                n_atoms = n_atoms_batch[j].item()
                if n_atoms == 0: continue
                
                descriptors = sym_calc.compute(R[j, :n_atoms], Z[j, :n_atoms], cell[j])
                all_descriptors.append(descriptors.cpu().numpy())
                
                species = [z2element.get(int(z.item()), 'Unknown') for z in Z[j, :n_atoms]]
                all_species.extend(species)
                
                metadata = [{'file': f"{file_stems[j]}.npz", 'atom_index': k, 'species': species[k]} for k in range(n_atoms)]
                all_metadata.extend(metadata)

    if not all_descriptors:
        return np.array([]), [], []
        
    return np.concatenate(all_descriptors, axis=0), all_species, all_metadata

def main():
    parser = argparse.ArgumentParser(description="Analyze descriptor space with PCA and reverse-analyze outliers.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory.")
    parser.add_argument('--num-outliers', type=int, default=10, help="Number of top outliers to analyze in detail.")
    args = parser.parse_args()

    output_dir = args.checkpoint_dir / "descriptor_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Config, Device, and Model Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config_path = args.checkpoint_dir / "config_used.json"
    if not config_path.exists():
        sys.exit(log(f"Error: config_used.json not found in '{args.checkpoint_dir}'.", level="ERROR"))
    with open(config_path, 'r') as f:
        config_data = json.load(f)

    PROCESSED_DATA_DIR = Path(config_data.get('PROCESSED_DATA_DIR'))
    R_CUT = config_data.get('R_CUT', 7.0)
    SPECIES = config_data.get('SPECIES', [])
    Z2ELEMENT = {int(k): v for k, v in config_data.get('Z2ELEMENT', {}).items()}

    sym_calc = SymmetryCalculator()
    
    # --- Data Loading ---
    splits_json_path = PROCESSED_DATA_DIR / "splits.json"
    train_loader = get_dataloader(splits_json=splits_json_path, processed_dir=PROCESSED_DATA_DIR, split='train', batch_size=32, shuffle=False, num_workers=0, pin_memory=False)
    test_loader = get_dataloader(splits_json=splits_json_path, processed_dir=PROCESSED_DATA_DIR, split='test', batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

    train_desc, train_species, _ = get_all_descriptors_with_metadata(train_loader, sym_calc, device, Z2ELEMENT)
    test_desc, test_species, test_metadata = get_all_descriptors_with_metadata(test_loader, sym_calc, device, Z2ELEMENT)

    if train_desc.size == 0 or test_desc.size == 0:
        sys.exit(log("No descriptors were generated. Exiting.", level="ERROR"))

    # --- PCA Analysis ---
    log("Performing PCA...")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_desc)
    test_scaled = scaler.transform(test_desc)
    
    pca = PCA(n_components=2)
    train_pca = pca.fit_transform(train_scaled)
    test_pca = pca.transform(test_scaled)
    log(f"Explained variance by PC1 and PC2: {pca.explained_variance_ratio_}")

    # --- PCA Visualization ---
    log("Generating PCA plot...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 10))
    colors = plt.cm.get_cmap('viridis', len(SPECIES))
    color_map = {sp: colors(i) for i, sp in enumerate(SPECIES)}

    for sp in SPECIES:
        idx_train = [i for i, s in enumerate(train_species) if s == sp]
        ax.scatter(train_pca[idx_train, 0], train_pca[idx_train, 1], label=f'Train-{sp}', alpha=0.2, s=20, color=color_map.get(sp))
        idx_test = [i for i, s in enumerate(test_species) if s == sp]
        ax.scatter(test_pca[idx_test, 0], test_pca[idx_test, 1], label=f'Test-{sp}', alpha=0.9, s=50, marker='x', color=color_map.get(sp))

    # --- Outlier Identification and Analysis ---
    log(f"Identifying top {args.num_outliers} outliers from test set...")
    # 訓練データ分布の中心(平均)と共分散を計算
    train_pca_mean = np.mean(train_pca, axis=0)
    train_pca_cov = np.cov(train_pca, rowvar=False)
    inv_cov = np.linalg.pinv(train_pca_cov) # 擬似逆行列で安定化

    # 各テスト点のマハラノビス距離を計算
    mahalanobis_dist = np.array([np.sqrt(np.dot(np.dot((x - train_pca_mean), inv_cov), (x - train_pca_mean).T)) for x in test_pca])
    
    outlier_indices = np.argsort(mahalanobis_dist)[::-1][:args.num_outliers]

    # プロット上に外れ値を示す
    ax.scatter(test_pca[outlier_indices, 0], test_pca[outlier_indices, 1],
               s=200, facecolors='none', edgecolors='red', linewidths=2, label=f'Top {args.num_outliers} Outliers')

    ax.set_xlabel('Principal Component 1'); ax.set_ylabel('Principal Component 2')
    ax.set_title(f'PCA of Descriptor Space ({args.checkpoint_dir.name})', fontsize=16)
    ax.legend(); fig.tight_layout()
    plt.savefig(output_dir / "descriptor_pca_with_outliers.png", dpi=300)
    plt.close(fig)
    log(f"PCA plot saved to: {output_dir / 'descriptor_pca_with_outliers.png'}")

    # --- Reverse Analysis and Reporting ---
    log("Performing reverse analysis on outliers...")
    report_path = output_dir / "outlier_environment_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n" + "Descriptor Space Outlier Analysis Report".center(70) + "\n" + "="*70 + "\n\n")
        f.write("This report details the local environment of atoms from the test set that were found\n")
        f.write("to be the furthest from the training data distribution in the PCA-reduced descriptor space.\n\n")

        for i, idx in enumerate(outlier_indices):
            metadata = test_metadata[idx]
            dist = mahalanobis_dist[idx]
            
            f.write(f"--- Outlier #{i+1} (Mahalanobis Dist: {dist:.2f}) ---\n")
            f.write(f"  File         : {metadata['file']}\n")
            f.write(f"  Atom         : Index {metadata['atom_index']} ({metadata['species']})\n")
            
            try:
                npz_path = PROCESSED_DATA_DIR / metadata['file']
                data = np.load(npz_path)
                neighbors, neighbor_distances = get_local_environment(data['R'], data['Z'], data['cell'], metadata['atom_index'], R_CUT, Z2ELEMENT)
                
                coord_str = ", ".join([f"{s}: {c}" for s, c in sorted(neighbors.items())])
                total_coord = sum(neighbors.values())
                f.write(f"  Coordination : {total_coord} ({coord_str})\n")
                f.write("  Distances (Top 5 nearest):\n")
                if not neighbor_distances:
                    f.write("    - No neighbors found within cutoff.\n")
                for sp, d in neighbor_distances[:5]:
                    f.write(f"    - {metadata['species']}-{sp:<2s} : {d:.3f} Å\n")

            except Exception as e:
                f.write(f"  ERROR: Could not analyze local environment: {e}\n")
            f.write("\n")

    log(f"Outlier analysis report saved to: {report_path}")

if __name__ == '__main__':
    main()