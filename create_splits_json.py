#!/usr/bin/env python3
"""
scripts/create_splits_json.py

コマンドライン引数として渡されたファイルパスのリストから、
'train' (Group1) と 'test' (Group2) に分かれた splits.json を生成する。
"""
import sys
import json
from pathlib import Path
import argparse

def main():
    parser = argparse.ArgumentParser(description="Generate splits.json from lists of file paths.")
    parser.add_argument('--group1-files', nargs='+', required=True, help="List of file paths for Group 1 (train).")
    parser.add_argument('--group2-files', nargs='+', help="List of file paths for Group 2 (test).")
    parser.add_argument('--output-path', type=Path, required=True, help="Path to save the output splits.json file.")
    args = parser.parse_args()

    # パスから拡張子を除いたファイル名（ステム）を抽出
    group1_stems = sorted([Path(p).stem for p in args.group1_files if p.strip()])
    group2_stems = sorted([Path(p).stem for p in args.group2_files if p.strip()]) if args.group2_files else []

    splits = {
        'train': group1_stems,
        'valid': [],  # この分析では使用しないが、互換性のために空リストを追加
        'test': group2_stems,
    }

    try:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(splits, f, indent=2)
        print(f"Successfully generated splits.json with {len(group1_stems)} train and {len(group2_stems)} test files at: {args.output_path}")
    except Exception as e:
        print(f"Error: Could not write splits.json to {args.output_path}: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()