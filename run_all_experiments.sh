#!/bin/bash

# --- 設定 ---

# 同時に実行するジョブの最大数。
MAX_CONCURRENT_JOBS=1

# 実行したい実験ディレクトリのリスト。
EXPERIMENT_DIRS=(
/home/sakoda/HDNNP_FORCE_PYTORCH/1008_111Pt1_121Pt1
)

# --- 実行関数 ---
run_experiment() {
    local project_dir="$1"
    local log_file="${project_dir}/run.log"
    local checkpoint_dir="${project_dir}/chkpt"

    # --- メインの実行ブロック ---
    # このブロック全体の出力がログファイルにリダイレクトされる
    {
        echo "========================================================================"
        echo "--- Starting Experiment in: ${project_dir}"
        echo "--- Log file: ${log_file}"
        echo "--- Checkpoint dir: ${checkpoint_dir}"
        echo "========================================================================"
        
        # チェックポイントディレクトリを作成
        mkdir -p "${checkpoint_dir}"

        # 各ステップを順番に実行。どれか一つでも失敗したらそこで停止する。
        echo "--- [Step 1/8] Starting Training ---" && \
        python "${project_dir}/scripts/run_train.py" --CHECKPOINT_DIR "${checkpoint_dir}" && \
        
        echo "--- [Step 2/8] Starting Inference ---" && \
        python "${project_dir}/scripts/run_infer.py" --CHECKPOINT_DIR "${checkpoint_dir}" && \
        
        echo "--- [Step 3/8] Analyzing Descriptors ---" && \
        python "${project_dir}/scripts/analyze_descriptors.py" --checkpoint-dir "${checkpoint_dir}" && \
        
        echo "--- [Step 4/8] Diagnosing Outliers ---" && \
        python "${project_dir}/scripts/diagnose_outliers.py" --checkpoint-dir "${checkpoint_dir}" --log-file "${log_file}" && \
        
        echo "--- [Step 5/8] Analyzing Environment ---" && \
        python "${project_dir}/scripts/analyze_environment.py" --checkpoint-dir "${checkpoint_dir}" && \
        
        echo "--- [Step 6/8] Analyzing Extrapolation ---" && \
        python "${project_dir}/scripts/analyze_extrapolation.py" --checkpoint-dir "${checkpoint_dir}" && \
        
        echo "--- [Step 7/8] Analyzing RDF ---" && \
        python "${project_dir}/scripts/analyze_rdf.py" --checkpoint-dir "${checkpoint_dir}" && \
        
        echo "--- [Step 8/8] Analyzing Outlier Angles ---" && \
        python "${project_dir}/scripts/analyze_outlier_angles.py" --checkpoint-dir "${checkpoint_dir}" && \
        
        echo "" && \
        echo "--- All steps for ${project_dir} completed successfully. ---"

    } > "${log_file}" 2>&1
}


# --- ジョブ管理ロジック (この下は変更不要) ---
job_count() {
    # 現在実行中のバックグラウンドジョブの数を数える
    jobs -p | wc -l
}

echo "Starting job scheduler for directory-based experiments..."
echo "Max concurrent jobs: ${MAX_CONCURRENT_JOBS}"
echo "Total jobs to run: ${#EXPERIMENT_DIRS[@]}"
echo "------------------------------------"

for dir_path in "${EXPERIMENT_DIRS[@]}"; do
    # 実行中のジョブ数が最大数に達しているかチェック
    while [ $(job_count) -ge ${MAX_CONCURRENT_JOBS} ]; do
        echo "Reached max concurrent jobs (${MAX_CONCURRENT_JOBS}). Waiting for a slot to open..."
        # 完了するジョブが出るまで待機する
        wait -n
    done
    
    # ディレクトリが存在するか確認
    if [ ! -d "${dir_path}" ]; then
        echo "Warning: Directory not found, skipping: ${dir_path}"
        continue
    fi
    
    echo "Launching job in: ${dir_path}"
    # run_experiment 関数をバックグラウンドで実行
    run_experiment "${dir_path}" &
    
    sleep 2 # ログが混ざらないように少し待つ
done

# 全てのバックグラウンドジョブが終了するのを待つ
echo "All jobs have been launched. Waiting for all to complete..."
wait
echo "All experiments have completed."