#!/usr/bin/env python3
"""
scripts/run_precompute.py

processed ディレクトリの npz ファイルを読み込み、対称性関数 G2/G3 を事前計算して
同じファイルに G2, G3 配列を追記保存するスクリプト。
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import torch

# プロジェクトルートをモジュール探索パスに追加
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from hdnnp.symmetry_calculator import SymmetryCalculator
from hdnnp.config import G2_ETA, G2_RS, G3_ETA, G3_LAM, G3_ZET

def main():
    parser = argparse.ArgumentParser(
        description="Precompute symmetry functions (G2/G3) and append to npz files"
    )
    # デフォルトはプロジェクトルート以下
    default_proc = project_root / 'data' / 'processed'
    parser.add_argument(
        '--processed-dir', '-p',
        type=Path,
        default=default_proc,
        help=f'Directory containing processed .npz files (default: {default_proc})'
    )
    args = parser.parse_args()
    processed_dir: Path = args.processed_dir

    # SymmetryCalculator の初期化
    sym_calc = SymmetryCalculator()
    n_sp_pairs = len(sym_calc.species_pairs)

    # 真の G2/G3 次元数
    dim_g2 = len(G2_ETA) * len(G2_RS) * n_sp_pairs
    dim_g3 = len(G3_ETA) * len(G3_LAM) * len(G3_ZET) * n_sp_pairs

    # 各サンプルを処理
    for npz_path in sorted(processed_dir.glob('*.npz')):
        print(f"Precomputing symmetry for {npz_path.name}...")
        # 元のデータロード
        data = dict(np.load(str(npz_path), allow_pickle=True))

        # テンソル化
        R = torch.from_numpy(data['R']).float()
        Z = torch.from_numpy(data['Z']).long()

        # G 全体を計算 (N, dim_g2+dim_g3)
        with torch.no_grad():
            G = sym_calc.compute(R, Z)
        G_np = G.cpu().numpy()

        # 分割
        G2 = G_np[:, :dim_g2]
        G3 = G_np[:, dim_g2: dim_g2 + dim_g3]

        # 追記保存: 元データに G2, G3 を追加して上書き
        out_dict = data.copy()
        out_dict['G2'] = G2
        out_dict['G3'] = G3
        np.savez_compressed(str(npz_path), **out_dict)

        print(f"Appended G2{G2.shape}, G3{G3.shape} to {npz_path.name}")

if __name__ == '__main__':
    main()
