#!/bin/bash

# --- 設定 ---
# 同時に実行する最大のジョブ数。マシンのCPUコア数などに合わせて調整してください。
MAX_JOBS=1

# スクリプトが置かれているディレクトリを基準にプロジェクトルートを設定
SCRIPT_DIR=$(cd $(dirname $0); pwd)
PROJECT_ROOT="/home/sakoda/HDNNP_FORCE_PYTORCH/1013_keitou"

# 結果を保存するベースディレクトリ
EXPERIMENTS_BASE_DIR="${PROJECT_ROOT}/experiments_output"


# --- 1つの実験を実行する関数 (変更あり) ---
run_experiment() {
    # ... (この部分は変更なし) ...
    RCUT=$1
    HIDDEN=$2
    ALPHA_E=$3
    BETA_F=$4
    HIDDEN_NAME=${HIDDEN// /_}
    RCUT_NAME="R${RCUT//./p}"
    ALPHA_E_NAME="A${ALPHA_E//./p}"
    BETA_F_NAME="B${BETA_F//./p}"
    RUN_NAME="${RCUT_NAME}_H${HIDDEN_NAME}_${ALPHA_E_NAME}_${BETA_F_NAME}"
    OUTPUT_DIR="${EXPERIMENTS_BASE_DIR}/${RUN_NAME}"
    LOG_FILE="${OUTPUT_DIR}/${RUN_NAME}.log"
    mkdir -p "${OUTPUT_DIR}"

    # --- 実行ブロック ---
    {
        # ... (Step 1-3 は変更なし) ...
        echo "========================================================================"
        echo "--- Starting Experiment: ${RUN_NAME}"
        echo "--- Output Directory:   ${OUTPUT_DIR}"
        echo "--- Log File:           ${LOG_FILE}"
        echo "--- Parameters:"
        echo "    R_CUT:          ${RCUT}"
        echo "    HIDDEN_LAYERS:  ${HIDDEN}"
        echo "    LOSS_ALPHA_E:   ${ALPHA_E}"
        echo "    LOSS_BETA_F:    ${BETA_F}"
        echo "========================================================================"
        
        echo ""
        echo "--- [Step 1/9] Running Training..."
        python "${PROJECT_ROOT}/scripts/run_train.py" \
            --R_CUT ${RCUT} \
            --HIDDEN_LAYERS ${HIDDEN} \
            --LOSS_ALPHA_E ${ALPHA_E} \
            --LOSS_BETA_F ${BETA_F} \
            --CHECKPOINT_DIR "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Training failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Training finished successfully."

        echo ""
        echo "--- [Step 2/9] Running Inference..."
        python "${PROJECT_ROOT}/scripts/run_infer.py" \
            --CHECKPOINT_DIR "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Inference failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Inference finished successfully."
        
        echo ""
        echo "--- [Step 3/9] Running Descriptor Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_descriptors.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Descriptor analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Descriptor analysis finished successfully."

        echo ""
        echo "--- [Step 4/9] Running Outlier Diagnosis..."
        python "${PROJECT_ROOT}/scripts/diagnose_outliers.py" \
            --checkpoint-dir "${OUTPUT_DIR}" \
            --log-file "${LOG_FILE}"
        if [ $? -ne 0 ]; then echo "!!! Outlier diagnosis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Outlier diagnosis finished successfully."

        echo ""
        echo "--- [Step 5/9] Running Environment Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_environment.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Environment analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Environment analysis finished successfully."

        echo ""
        echo "--- [Step 6/9] Running Extrapolation Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_extrapolation.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Extrapolation analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Extrapolation analysis finished successfully."

        echo ""
        echo "--- [Step 7/9] Running RDF Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_rdf.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! RDF analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- RDF analysis finished successfully."

        # ▼▼▼ 修正・追加箇所 ▼▼▼
        # --- ステップ8: 外れ値原子の角度分布分析 (個別分析) ---
        echo ""
        echo "--- [Step 8/9] Running Outlier Angle Distribution Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_outlier_angles.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Outlier Angle analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Outlier Angle analysis finished successfully."

        # --- ステップ9: 全体の角度分布分析 (全体分析) ---
        echo ""
        echo "--- [Step 9/9] Running Overall Angle Distribution Analysis..."
        python "${PROJECT_ROOT}/scripts/analyze_angle_distributions.py" \
            --checkpoint-dir "${OUTPUT_DIR}"
        if [ $? -ne 0 ]; then echo "!!! Overall Angle analysis failed for ${RUN_NAME}"; exit 1; fi
        echo "--- Overall Angle analysis finished successfully."
        # ▲▲▲ ここまで ▲▲▲

        echo "--- Experiment ${RUN_NAME} completed."

    } > "${LOG_FILE}" 2>&1
}

# --- (以降の実行ロジックは変更なし) ---
declare -a experiments
experiments=(
    "4.0 '20 20' 1.0 0.1"
    "5.0 '20 20' 1.0 0.1"
    "6.0 '20 20' 1.0 0.1"
    "7.0 '20 20' 1.0 0.1"
    "8.0 '20 20' 1.0 0.1"


)

echo "Starting experiment suite. Max parallel jobs: ${MAX_JOBS}"
for params in "${experiments[@]}"; do
    if [[ $(jobs -r -p | wc -l) -ge $MAX_JOBS ]]; then
        wait -n
    fi
    eval "run_experiment ${params}" &
done

wait

echo ""
echo "========================================================================"
echo "--- All experiments finished successfully. ---"
echo "========================================================================"