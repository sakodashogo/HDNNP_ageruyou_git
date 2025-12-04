#!/usr/bin/env python3
"""
scripts/generate_config_json.py

hdnnp.config モジュールの現在の設定値を読み込み、
それをJSONファイルとして出力するヘルパースクリプト。
"""
import sys
import json
from pathlib import Path
import argparse

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

def main():
    parser = argparse.ArgumentParser(description="Generate a JSON file from the current hdnnp.config settings.")
    parser.add_argument('--output-path', type=Path, required=True, help="Path to save the output JSON file.")
    args = parser.parse_args()

    config_dict = {
        key: getattr(hdnnp_config, key)
        for key in dir(hdnnp_config)
        if not key.startswith('__') and not callable(getattr(hdnnp_config, key))
    }

    # PathオブジェクトやタプルなどをJSONシリアライズ可能な型に変換
    for key, value in config_dict.items():
        if isinstance(value, Path):
            config_dict[key] = str(value.resolve())
        elif isinstance(value, tuple):
            config_dict[key] = list(value)

    try:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4)
        print(f"Successfully generated config JSON at: {args.output_path}")
    except Exception as e:
        print(f"Error: Could not write config to {args.output_path}: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()