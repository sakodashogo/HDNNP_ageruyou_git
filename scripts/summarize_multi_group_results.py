#!/usr/bin/env python3
"""
scripts/summarize_multi_group_results.py

run_multiple_analyses.sh や run_comprehensive_analysis.sh で生成された
複数の分析結果ディレクトリをスキャンし、各分析で生成された data.csv や
サマリーテキストファイルを読み込んで結合し、複数の比較しやすい最終サマリー
CSVレポートを生成する。
"""
import sys
import re
from pathlib import Path
import argparse
import pandas as pd

def log(message, level="INFO"):
    """コンソールに色付きでメッセージを出力する"""
    colors = {"INFO": "\033[32m", "WARN": "\033[33m", "ERROR": "\033[31m", "RESET": "\033[0m"}
    print(f"{colors.get(level, '')}[{level}]{colors['RESET']} {message}")

def process_lacking_data(summary_file_path: Path, group_name: str) -> list:
    """lacking_distances_summary.txt や lacking_angles_summary.txt をパースする"""
    if not summary_file_path.exists():
        return []

    content = summary_file_path.read_text()
    # "Overall Summary" セクションからデータを抽出
    summary_section = re.search(r"--- Overall Summary.*?---(.*?)---", content, re.DOTALL)
    if not summary_section:
        return []

    # 正規表現で各行をパース
    pattern = re.compile(
        r"\s*\d+\s*\|\s*(?P<name>[\w-]+)\s*\|\s*\[\s*(?P<start>[\d.]+)\s*-\s*(?P<end>[\d.]+)\]\s*\|\s*(?P<diff>[\d.]+)%"
    )
    
    found_data = []
    for line in summary_section.group(1).splitlines():
        match = pattern.match(line)
        if match:
            data = match.groupdict()
            data['comparison_group'] = group_name
            # データ型を変換
            data['start'] = float(data['start'])
            data['end'] = float(data['end'])
            data['diff'] = float(data['diff'])
            found_data.append(data)
    return found_data


def main():
    parser = argparse.ArgumentParser(description="Summarize results from multiple single-group analyses into CSV files.")
    default_dir = Path(__file__).resolve().parent.parent / "results_multi_group_analysis"
    parser.add_argument('--results-dir', type=Path, default=default_dir, help=f"Directory containing multiple analysis results (default: {default_dir})")
    parser.add_argument('--output-dir', '-o', type=Path, help="Directory to save the summary CSV files (default: <results-dir>/_Summary_Reports)")
    args = parser.parse_args()

    if not args.results_dir.is_dir():
        log(f"エラー: 指定された結果ディレクトリが見つかりません: {args.results_dir}", level="ERROR"); sys.exit(1)
    
    output_dir = args.output_dir if args.output_dir else args.results_dir / "_Summary_Reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    log(f"サマリーレポートの出力先: {output_dir}")

    all_rdf_dfs = []
    all_adf_dfs = []
    all_coord_dfs = []
    all_lacking_rdf = []
    all_lacking_adf = []

    for analysis_dir in sorted(args.results_dir.iterdir()):
        if not analysis_dir.is_dir() or analysis_dir.name.startswith('_'): continue
        
        # タイムスタンプ部分を除いたグループ名を取得
        group_name = re.sub(r'_\d{8}_\d{4}$', '', analysis_dir.name)
        log(f"Processing: {analysis_dir.name} (Group: {group_name})")

        # --- 各種data.csvの読み込み ---
        for analysis_type, data_list in [("rdf", all_rdf_dfs), ("adf", all_adf_dfs), ("coordination", all_coord_dfs)]:
            csv_path = analysis_dir / f"{analysis_type}_analysis" / f"{analysis_type}_data.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    df['group'] = group_name
                    data_list.append(df)
                except Exception as e:
                    log(f"  - Warning: Failed to read {csv_path}: {e}", level="WARN")

        # --- 不足データのサマリーテキストを探索・解析 ---
        rdf_summary_path = analysis_dir / "rdf_advanced_analysis" / "rdf_analysis_summary.txt"
        if rdf_summary_path.exists():
             all_lacking_rdf.extend(process_lacking_data(rdf_summary_path, group_name))
        
        adf_summary_path = analysis_dir / "adf_advanced_analysis" / "adf_analysis_summary.txt"
        if adf_summary_path.exists():
             all_lacking_adf.extend(process_lacking_data(adf_summary_path, group_name))


    # --- 各サマリーCSVの生成 ---
    try:
        # 1. RDFサマリー
        if all_rdf_dfs:
            df_rdf_combined = pd.concat(all_rdf_dfs, ignore_index=True)
            df_rdf_pivot = df_rdf_combined.pivot_table(
                index='group', columns='pair', values=['peak_pos', 'peak_hgt', 'peak_fwhm']
            ).round(3)
            # 列の階層を整理
            df_rdf_pivot.columns = [f"{val}_{pair}" for val, pair in df_rdf_pivot.columns]
            df_rdf_pivot.to_csv(output_dir / "summary_rdf_by_group.csv")
            log(f"  - RDFサマリー (グループ別) を保存しました。")

        # 2. ADFサマリー
        if all_adf_dfs:
            df_adf_combined = pd.concat(all_adf_dfs, ignore_index=True)
            
            # --- ▼▼▼ 修正箇所 ▼▼▼ ---
            # intensity_*deg カラムを明示的に指定
            intensity_cols = [col for col in df_adf_combined.columns if 'intensity' in col]

            df_adf_pivot = df_adf_combined.pivot_table(
                index='group', columns='triplet', values=intensity_cols
            ).round(4)
            
            # 列名をフラット化
            df_adf_pivot.columns = [f"{val}_{triplet}" for val, triplet in df_adf_pivot.columns]

            # 角度に基づいて列をソートするためのキー関数
            def sort_key_adf(col_name):
                match = re.search(r"intensity_([\d\.]+)deg_.*", col_name)
                if match:
                    return float(match.group(1))
                return float('inf') # マッチしない列は最後に回す
            
            # ソートして列を並べ替え
            sorted_columns = sorted(df_adf_pivot.columns, key=sort_key_adf)
            df_adf_pivot = df_adf_pivot[sorted_columns]

            df_adf_pivot.to_csv(output_dir / "summary_adf_by_group.csv")
            log(f"  - ADFサマリー (グループ別) を保存しました。")
            
            # --- 中心原子ごとにADFサマリーを分割して保存 ---
            center_atom_pattern = re.compile(r'.*-\((.*?)\)')
            df_adf_combined['center_atom'] = df_adf_combined['triplet'].apply(
                lambda x: center_atom_pattern.match(x).group(1) if center_atom_pattern.match(x) else None
            )
            unique_center_atoms = df_adf_combined['center_atom'].dropna().unique()

            for atom in unique_center_atoms:
                df_center_atom = df_adf_combined[df_adf_combined['center_atom'] == atom]
                if not df_center_atom.empty:
                    # intensity_*deg カラムを明示的に指定
                    df_pivot_center = df_center_atom.pivot_table(
                        index='group', columns='triplet', values=intensity_cols
                    ).round(4)
                    df_pivot_center.columns = [f"{val}_{triplet}" for val, triplet in df_pivot_center.columns]
                    
                    # こちらも角度でソート
                    sorted_cols_center = sorted(df_pivot_center.columns, key=sort_key_adf)
                    df_pivot_center = df_pivot_center[sorted_cols_center]
                    
                    output_filename = output_dir / f"summary_adf_by_center_{atom}.csv"
                    df_pivot_center.to_csv(output_filename)
                    log(f"  - ADFサマリー (中心原子: {atom}) を保存しました。")

            # --- トリプレットごとにADFサマリーを分割して保存 ---
            unique_triplets = df_adf_combined['triplet'].dropna().unique()
            for triplet in unique_triplets:
                df_triplet = df_adf_combined[df_adf_combined['triplet'] == triplet]
                if not df_triplet.empty:
                    # 角度でソートするためのキー関数
                    def sort_key_intensity(col_name):
                        match = re.search(r"intensity_([\d\.]+)deg", col_name)
                        if match:
                            return float(match.group(1))
                        return float('inf')
                    
                    sorted_intensity_cols = sorted(intensity_cols, key=sort_key_intensity)
                    
                    # 必要なカラムだけを選択
                    df_pivot_triplet = df_triplet[['group'] + sorted_intensity_cols]
                    df_pivot_triplet = df_pivot_triplet.set_index('group').round(4)
                    
                    # triplet名をファイル名として使えるようにサニタイズ
                    safe_triplet_name = triplet.replace("(", "").replace(")", "").replace("-", "_")
                    output_filename = output_dir / f"summary_adf_by_triplet_{safe_triplet_name}.csv"
                    df_pivot_triplet.to_csv(output_filename)
                    log(f"  - ADFサマリー (トリプレット: {triplet}) を保存しました。")
            # --- ▲▲▲ 修正ここまで ▲▲▲

        # 3. 配位数サマリー
        if all_coord_dfs:
            df_coord_combined = pd.concat(all_coord_dfs, ignore_index=True)
            df_coord_pivot = df_coord_combined.set_index(['group', 'center_atom']).unstack(level='center_atom').round(2)
            df_coord_pivot.columns = [f"{val}_{center}" for val, center in df_coord_pivot.columns]
            df_coord_pivot.to_csv(output_dir / "summary_coordination_by_group.csv")
            log(f"  - 配位数サマリー (グループ別) を保存しました。")

        # 4. 統合サマリー
        if all_rdf_dfs and all_adf_dfs and all_coord_dfs:
            # RDFから第一ピーク位置を抽出
            df_rdf_main_peak = pd.concat(all_rdf_dfs, ignore_index=True).pivot_table(index='group', columns='pair', values='peak_pos')
            df_rdf_main_peak.columns = [f"rdf_peak_{col}" for col in df_rdf_main_peak.columns]

            # ADFから特定角度の強度を抽出
            df_adf_intensity_combined = pd.concat(all_adf_dfs, ignore_index=True)
            intensity_cols = [col for col in df_adf_intensity_combined.columns if 'intensity' in col]

            df_adf_intensity = df_adf_intensity_combined.pivot_table(index='group', columns='triplet', values=intensity_cols)
            
            df_adf_intensity.columns = [f"adf_{val}_{triplet}" for val, triplet in df_adf_intensity.columns]
            
            # 角度に基づいて列をソートするためのキー関数
            def sort_key_all_metrics(col_name):
                match = re.search(r"adf_intensity_([\d\.]+)deg_.*", col_name)
                if match:
                    return float(match.group(1))
                return float('inf')

            # ソートして列を並べ替え
            sorted_adf_columns = sorted(df_adf_intensity.columns, key=sort_key_all_metrics)
            df_adf_intensity = df_adf_intensity[sorted_adf_columns]

            # 配位数から平均CNを抽出
            df_coord_mean_cn = pd.concat(all_coord_dfs, ignore_index=True).pivot_table(index='group', columns='center_atom', values='mean_cn')
            df_coord_mean_cn.columns = [f"mean_cn_{col}" for col in df_coord_mean_cn.columns]

            # すべてのマトリクスを結合
            df_summary_all = pd.concat([df_rdf_main_peak, df_adf_intensity, df_coord_mean_cn], axis=1).round(3)
            df_summary_all.to_csv(output_dir / "summary_all_metrics.csv")
            log(f"  - 統合サマリー を保存しました。")
            
        # 5. 不足データのサマリー
        if all_lacking_rdf:
            df_lacking_rdf = pd.DataFrame(all_lacking_rdf).sort_values(by=['comparison_group', 'diff'], ascending=[True, False])
            df_lacking_rdf.to_csv(output_dir / "summary_lacking_distances.csv", index=False)
            log(f"  - 不足距離データのサマリー を保存しました。")

        if all_lacking_adf:
            df_lacking_adf = pd.DataFrame(all_lacking_adf).sort_values(by=['comparison_group', 'diff'], ascending=[True, False])
            df_lacking_adf.to_csv(output_dir / "summary_lacking_angles.csv", index=False)
            log(f"  - 不足角度データのサマリー を保存しました。")

        log(f"\n全てのサマリーCSVが正常に生成されました。", level="INFO")

    except Exception as e:
        log(f"\nエラー: CSVファイルの書き込みに失敗しました: {e}", level="ERROR")

if __name__ == '__main__':
    main()