#!/bin/bash

# --- 実行ロジック ---

# スクリプトが置かれている絶対パスを取得
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

# 安全性チェック
if [ -z "${SCRIPT_DIR}" ] || [ "${SCRIPT_DIR}" == "/" ]; then
    echo "!!! エラー: スクリプトのディレクトリを正しく特定できませんでした。処理を中断します。"
    exit 1
fi

# --- 設定 ---

# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#
#       ↓ ↓ ↓ 毎回、この行に分析の内容を表す名前を付けてください ↓ ↓ ↓
#
          ANALYSIS_NAME="Al6Fe_Pt_3"
#
#       (例: "Fe_bulk_data", "run3_Alloys" など)
#       (スペースを含まない英数字とアンダースコア(_)を推奨します)
#
# ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★


# 実行日時を取得
TIMESTAMP=$(date "+%Y%m%d_%H%M")

# 結果を保存するディレクトリ
OUTPUT_DIR="${SCRIPT_DIR}/results_single_${ANALYSIS_NAME}_${TIMESTAMP}"


# --- ↓↓↓ ここに分析したいファイルのパスをそのまま貼り付け ↓↓↓ ---
read -r -d '' FILES_TEXT <<-'EOF'
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0012.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0013.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0014.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0015.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0016.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0017.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0018.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_w_koredekimari/data/processed/Al6Fe_Pt_3_frame0019.npz
EOF


# --- 実行ロジック (この下は変更不要) ---

# 貼り付けられたテキストからファイルパスのリストを生成
FILES=()
while IFS= read -r line; do
    if [[ -n "$line" && "$line" == *.npz ]]; then
        FILES+=("$line")
    fi
done <<< "$FILES_TEXT"

if [ ${#FILES[@]} -eq 0 ]; then
    echo "!!! エラー: 分析対象の.npzファイルがありません。'EOF'マーカーの間にファイルパスを貼り付けてください。"
    exit 1
fi

echo "========================================================================"
echo "--- 単独グループの詳細構造分析を開始します"
echo "--- 出力ディレクトリ: ${OUTPUT_DIR}"
echo "--- 対象ファイル数: ${#FILES[@]}"
echo "========================================================================"

mkdir -p "${OUTPUT_DIR}/rdf_analysis"
mkdir -p "${OUTPUT_DIR}/adf_analysis"
mkdir -p "${OUTPUT_DIR}/coordination_analysis"

# RDFプロットと分析レポート生成スクリプトを実行
echo ""
echo "--- [Step 1/3] RDF（動径分布関数）の分析を実行中..."
python "${SCRIPT_DIR}/scripts/plot_rdf_single_group.py" \
    --files "${FILES[@]}" \
    --output-dir "${OUTPUT_DIR}/rdf_analysis"
if [ $? -ne 0 ]; then echo "!!! RDF分析でエラーが発生しました。"; exit 1; fi
echo "--- RDF分析が正常に完了しました。"

# ADFプロットと分析レポート生成スクリプトを実行
echo ""
echo "--- [Step 2/3] ADF（角度分布関数）の分析を実行中..."
python "${SCRIPT_DIR}/scripts/plot_adf_single_group.py" \
    --files "${FILES[@]}" \
    --output-dir "${OUTPUT_DIR}/adf_analysis"
if [ $? -ne 0 ]; then echo "!!! ADF分析でエラーが発生しました。"; exit 1; fi
echo "--- ADF分析が正常に完了しました。"

# 配位数分析スクリプトを実行
echo ""
echo "--- [Step 3/3] 配位構造の分析を実行中..."
python "${SCRIPT_DIR}/scripts/analyze_coordination_single_group.py" \
    --files "${FILES[@]}" \
    --output-dir "${OUTPUT_DIR}/coordination_analysis"
if [ $? -ne 0 ]; then echo "!!! 配位数分析でエラーが発生しました。"; exit 1; fi
echo "--- 配位数分析が正常に完了しました。"


echo ""
echo "========================================================================"
echo "--- 全ての分析が完了しました。結果は ${OUTPUT_DIR} に保存されています。"
echo "========================================================================"