#!/bin/bash

# ======================================================================
# run_comprehensive_analysis.sh (v7 - カットオフ半径の設定機能追加)
#
# Group1 (Train) と Group2 (Test) のデータ群について、詳細な比較分析を
# 実行するための統括スクリプト。
# このファイル内の「設定セクション」を編集して使用します。
# ======================================================================

# --- 安全設定 ---
# エラーが発生した場合でも、どのステップで失敗したかを表示するため set -e を削除し、
# 各コマンドの後にエラーチェックを追加します。

# --- 設定セクション (ここを編集してください) ---

# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#
#       ↓ ↓ ↓ 毎回、この行に比較の内容を表す名前を付けてください ↓ ↓ ↓
#
          ANALYSIS_NAME="121Pt2_vs_121Pt1_Rc5.9_rdfrmax5.9" 
#
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★


# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#
#       ↓ ↓ ↓ 解析に使用するカットオフ半径 (R_CUT) を指定してください ↓ ↓ ↓
#
          R_CUT_VALUE="5.9"
#
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★


# --- ↓↓↓ ここにGroup 1 (訓練データ) のファイルパスのリストをそのまま貼り付け ↓↓↓ ---
read -r -d '' GROUP1_FILES_TEXT <<-'EOF'

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al1_frame0034.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al2_frame0041.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al3_frame0030.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al4_frame0034.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al5_frame0037.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al6_frame0022.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al7_frame0023.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al8_frame0020.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al9_frame0032.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al10_frame0004.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al11_frame0020.npz




/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al12_frame0016.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al13_frame0022.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al14_frame0019.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Al15_frame0018.npz

/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Fe1_frame0032.npz


/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Fe2_frame0032.npz



/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Fe3_frame0032.npz



/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Fe4_frame0034.npz



/home/sakoda/HDNNP_FORCE_PYTORCH/1016_121Pt2last_121Pt1/data/processed/121_Pt2_Fe5_frame0032.npz
EOF

# --- ↓↓↓ ここにGroup 2 (テストデータ) のファイルパスのリストをそのまま貼り付け ↓↓↓ ---
read -r -d '' GROUP2_FILES_TEXT <<-'EOF'
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al02_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al03_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al04_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al05_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al06_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al07_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al08_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al09_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al10_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al11_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al12_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al13_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al14_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Alreplace_Al15_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe02_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe03_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe04_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_kairyou/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe05_frame0000.npz
EOF


# --- 実行ロジック (この下は変更不要) ---

# --- 1. パスとディレクトリの設定 ---
TIMESTAMP=$(date "+%Y%m%d_%H%M")
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
CHECKPOINT_DIR="${SCRIPT_DIR}/results_comprehensive_${ANALYSIS_NAME}_${TIMESTAMP}"

GROUP1_FILES=()
while IFS= read -r line; do
    if [[ -n "$line" && ! "$line" =~ ^\s*# ]]; then
        GROUP1_FILES+=("$line")
    fi
done <<< "$GROUP1_FILES_TEXT"

GROUP2_FILES=()
while IFS= read -r line; do
    if [[ -n "$line" && ! "$line" =~ ^\s*# ]]; then
        GROUP2_FILES+=("$line")
    fi
done <<< "$GROUP2_FILES_TEXT"

if [ ${#GROUP1_FILES[@]} -eq 0 ] || [ ${#GROUP2_FILES[@]} -eq 0 ]; then
    echo "エラー: Group 1 または Group 2 に有効な.npzファイルがありません。"
    exit 1
fi

echo "========================================================================"
echo "--- 詳細比較分析を開始します ---"
echo "分析名: ${ANALYSIS_NAME}"
echo "出力先: ${CHECKPOINT_DIR}"
echo "Group 1 ファイル数: ${#GROUP1_FILES[@]}"
echo "Group 2 ファイル数: ${#GROUP2_FILES[@]}"
echo "カットオフ半径 (R_CUT): ${R_CUT_VALUE}"
echo "========================================================================"

# --- 2. 分析用の一時的な環境設定 ---
echo ""
echo "--- [準備] 分析用の設定ファイルとデータリンクを作成中... ---"
mkdir -p "${CHECKPOINT_DIR}"
TEMP_PROCESSED_DIR="${CHECKPOINT_DIR}/temp_processed_for_analysis"
mkdir -p "${TEMP_PROCESSED_DIR}"

# ▼▼▼ 修正箇所: データファイルへのシンボリックリンクを作成 ▼▼▼
echo "  - シンボリックリンクを作成しています..."
ALL_FILES=("${GROUP1_FILES[@]}" "${GROUP2_FILES[@]}")
for f in "${ALL_FILES[@]}"; do
    if [ -f "$f" ]; then
        # 既存のリンクは無視して作成 (-f オプション)
        ln -sf "$f" "${TEMP_PROCESSED_DIR}/"
    else
        echo "  - 警告: ファイルが見つかりません、リンクを作成できませんでした: $f"
    fi
done
echo "  - シンボリックリンクの作成が完了しました。"


CONFIG_JSON_PATH="${CHECKPOINT_DIR}/config_used.json"
python "${SCRIPT_DIR}/generate_config_json.py" --output-path "${CONFIG_JSON_PATH}"

sed -i.bak "s|\(\"PROCESSED_DATA_DIR\":\s*\).*|\1\"${TEMP_PROCESSED_DIR}\",|" "${CONFIG_JSON_PATH}" && rm "${CONFIG_JSON_PATH}.bak"

# ▼▼▼ 新規追加: R_CUTの値をconfig_used.jsonに設定 ▼▼▼
sed -i.bak "s|\(\"R_CUT\":\s*\).*|\1${R_CUT_VALUE},|" "${CONFIG_JSON_PATH}" && rm "${CONFIG_JSON_PATH}.bak"
echo "  - config_used.json を生成し、R_CUT=${R_CUT_VALUE} に設定しました。"

SPLITS_JSON_PATH="${TEMP_PROCESSED_DIR}/splits.json"
python "${SCRIPT_DIR}/create_splits_json.py" \
    --group1-files "${GROUP1_FILES[@]}" \
    --group2-files "${GROUP2_FILES[@]}" \
    --output-path "${SPLITS_JSON_PATH}"
echo "  - splits.json を生成しました。"
echo "--- [準備完了] ---"

# --- 3. 各分析スクリプトの実行 ---

# --- Step 1: RDF/ADFの深化分析 ---
echo ""
echo "--- [Step 1/3] RDF/ADFの深化分析を実行中... ---"
python "${SCRIPT_DIR}/scripts/plot_rdf_adf_comparison.py" --checkpoint-dir "${CHECKPOINT_DIR}"
if [ $? -ne 0 ]; then echo "!!! FAILED: plot_rdf_adf_comparison.py"; exit 1; fi
echo "--- RDF/ADF分析が正常に完了しました。---"

# --- Step 2: 配位数・配位原子種の統計的比較 ---
echo ""
echo "--- [Step 2/3] 配位構造の統計的比較分析を実行中... ---"
python "${SCRIPT_DIR}/scripts/analyze_coordination.py" --checkpoint-dir "${CHECKPOINT_DIR}"
if [ $? -ne 0 ]; then echo "!!! FAILED: analyze_coordination.py"; exit 1; fi
echo "--- 配位構造分析が正常に完了しました。---"

# --- Step 3: 訓練データの被覆状況サマリー ---
echo ""
echo "--- [Step 3/3] 訓練データ被覆分析を実行中... ---"
python "${SCRIPT_DIR}/scripts/analyze_training_coverage.py" --checkpoint-dir "${CHECKPOINT_DIR}" --diff-threshold 0.005 --top-k 8
if [ $? -ne 0 ]; then echo "!!! FAILED: analyze_training_coverage.py"; exit 1; fi
echo "--- 訓練データ被覆分析が正常に完了しました。---"

# --- Step 3: 対称性関数空間のPCA分析 (無効化) ---
# echo ""
# echo "--- [Step 3/3] 記述子空間のPCA分析と外挿原子の逆解析を実行中... ---"
# python "${SCRIPT_DIR}/scripts/analyze_descriptors_detailed.py" --checkpoint-dir "${CHECKPOINT_DIR}"
# if [ $? -ne 0 ]; then echo "!!! FAILED: analyze_descriptors_detailed.py"; exit 1; fi
# echo "--- 記述子空間分析が正常に完了しました。---"

# --- 4. クリーンアップ ---
rm -rf "${TEMP_PROCESSED_DIR}"
echo ""
echo "--- [クリーンアップ] 一時ファイルを削除しました。 ---"

echo ""
echo "========================================================================"
echo "--- 全ての分析が完了しました。 ---"
echo "結果は ${CHECKPOINT_DIR} 内の各分析ディレクトリに保存されています。"
echo "========================================================================"