#!/bin/bash

# ======================================================================
# run_multiple_analyses.sh
#
# 複数のデータグループに対して、単独グループ分析を連続または並列で実行する
# ための管理スクリプト。
# このファイル内の「設定セクション」を編集して使用します。
# ======================================================================

# --- 安全設定 ---
# エラーが発生した場合はスクリプトを停止する
set -euo pipefail

# --- 設定セクション (ここを編集してください) ---

# 1. 同時に実行するジョブの最大数
#    (例: 1 に設定すると、1つずつ順番に実行します)
MAX_CONCURRENT_JOBS=20

# 2. 全ての結果を保存する親ディレクトリ
#    (このスクリプトがある場所に作成されます)
RESULTS_BASE_DIR="$(dirname "$(readlink -f "$0")")/results_multi_group_analysis"


# 3. ★★★ 分析したいグループをここに追加・編集します ★★★
#    - declare -A で複数のグループを定義します。
#    - [分析名]="..." の形式でグループを追加できます。
#    - 分析名は結果ディレクトリの名前に使われます (英数字とアンダースコアを推奨)。
#    - "..." の部分には、分析したい.npzファイルのパスを貼り付けます。

declare -A ANALYSIS_GROUPS

ANALYSIS_GROUPS["Pt"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0009.npz"

ANALYSIS_GROUPS["Fe"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0004.npz
"

ANALYSIS_GROUPS["111Pt1"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al1_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al3_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al4_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al5_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al6_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al7_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al8_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al9_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al10_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al11_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al12_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al13_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al14_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Al15_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Fe1_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Fe2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Fe3_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Fe4_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111_Pt1_Fe5_frame0000.npz
"

ANALYSIS_GROUPS["111Pt0"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify001_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify002_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify003_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify004_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify005_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify006_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify007_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify008_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify009_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify010_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify011_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify012_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify013_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify014_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify015_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify016_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify017_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify018_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify019_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/111Pt0_modify020_frame0000.npz
"

ANALYSIS_GROUPS["Al"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al_bulk_4atom_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al_bulk_4atom_frame0001.npz
"
ANALYSIS_GROUPS["Al2Fe"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al2Fe_01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al2Fe_frame0000.npz
"
ANALYSIS_GROUPS["Al2Pt"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al2Pt_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al2Pt_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al2Pt_frame0002.npz
"
ANALYSIS_GROUPS["Al6Fe"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_frame0000.npz
"


ANALYSIS_GROUPS["Al6Fe_Pt_1"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0012.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0013.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0014.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0015.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0016.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0017.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_1_frame0018.npz
"
ANALYSIS_GROUPS["Al6Fe_Pt_2"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0012.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0013.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0014.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0015.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0016.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0017.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0018.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_2_frame0019.npz
"
ANALYSIS_GROUPS["Al6Fe_Pt_3"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0012.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0013.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0014.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0015.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0016.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0017.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0018.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_3_frame0019.npz
"
ANALYSIS_GROUPS["Al6Fe_Pt_4"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0012.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0013.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0014.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0015.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0016.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0017.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0018.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0019.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0020.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0021.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0022.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0023.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0024.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0025.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0026.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al6Fe_Pt_4_frame0027.npz
"
ANALYSIS_GROUPS["121Pt1"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al02_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al03_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al04_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al05_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al06_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al07_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al08_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al09_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al10_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al11_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al12_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al13_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al14_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Alreplace_Al15_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe02_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe03_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe04_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Al13Fe4_121_Pt1_Fereplace_Fe05_frame0000.npz
"
ANALYSIS_GROUPS["AlFe"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_frame0000.npz
"
ANALYSIS_GROUPS["AlFe_Pt_1"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_1_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_1_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_1_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_1_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_1_frame0004.npz
"
ANALYSIS_GROUPS["AlFe_Pt_2"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe_Pt_2_frame0007.npz
"
ANALYSIS_GROUPS["AlFe3"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_01_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_frame0000.npz
"

ANALYSIS_GROUPS["AlFe3_Pt_1"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_1_frame0009.npz
"

ANALYSIS_GROUPS["AlFe3_Pt_2"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0009.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0010.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0011.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlFe3_Pt_2_frame0012.npz
"

ANALYSIS_GROUPS["AlPt3"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlPt3_tuduki_2_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlPt3_tuduki_2_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlPt3_tuduki_2_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/AlPt3_tuduki_2_frame0003.npz
"

ANALYSIS_GROUPS["Fe"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe_bulk_frame0004.npz
"

ANALYSIS_GROUPS["Fe3Pt"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe3Pt_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe3Pt_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe3Pt_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Fe3Pt_frame0003.npz
"

ANALYSIS_GROUPS["FePt3"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/FePt3_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/FePt3_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/FePt3_frame0002.npz
"

ANALYSIS_GROUPS["Pt"]="
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0000.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0001.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0002.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0003.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0004.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0005.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0006.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0007.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0008.npz
/home/sakoda/HDNNP_FORCE_PYTORCH/1011_rdf_adf_ww_shuusei/data/processed/Pt_frame0009.npz
"
# さらに追加する場合は、以下のように追記します
# ANALYSIS_GROUPS["Another_Group_Name"]="
# /path/to/another/file1.npz
# /path/to/another/file2.npz
# "


# --- 実行関数 (この下は変更不要) ---

# 1つのグループの分析を実行する関数
run_analysis_group() {
    local group_name="$1"
    local files_text="$2"
    local script_dir=$(dirname "$(readlink -f "$0")")
    local timestamp=$(date "+%Y%m%d_%H%M")
    local output_dir="${RESULTS_BASE_DIR}/${group_name}_${timestamp}"
    local log_file="${output_dir}/run_analysis.log"

    # ファイルパスのリストを配列に変換
    local files=()
    while IFS= read -r line; do
        if [[ -n "$line" && "$line" == *.npz ]]; then
            files+=("$line")
        fi
    done <<< "$files_text"

    if [ ${#files[@]} -eq 0 ]; then
        echo "!!! 警告: グループ '${group_name}' に有効な.npzファイルが見つかりません。スキップします。"
        return
    fi

    mkdir -p "${output_dir}"

    # このブロック全体の出力がログファイルにリダイレクトされる
    {
        echo "========================================================================"
        echo "--- 分析開始: ${group_name}"
        echo "--- 出力先: ${output_dir}"
        echo "--- 対象ファイル数: ${#files[@]}"
        echo "========================================================================"

        # Step 1: RDF (動径分布関数) の分析
        echo ""
        echo "--- [Step 1/3] RDF分析を実行中..."
        python "${script_dir}/scripts/plot_rdf_single_group.py" \
            --files "${files[@]}" \
            --output-dir "${output_dir}/rdf_analysis"
        if [ $? -ne 0 ]; then echo "!!! RDF分析でエラーが発生しました。"; exit 1; fi
        echo "--- RDF分析が正常に完了しました。"

        # Step 2: ADF (角度分布関数) の分析
        echo ""
        echo "--- [Step 2/3] ADF分析を実行中..."
        python "${script_dir}/scripts/plot_adf_single_group.py" \
            --files "${files[@]}" \
            --output-dir "${output_dir}/adf_analysis"
        if [ $? -ne 0 ]; then echo "!!! ADF分析でエラーが発生しました。"; exit 1; fi
        echo "--- ADF分析が正常に完了しました。"

        # Step 3: 配位構造の分析
        echo ""
        echo "--- [Step 3/3] 配位構造の分析を実行中..."
        python "${script_dir}/scripts/analyze_coordination_single_group.py" \
            --files "${files[@]}" \
            --output-dir "${output_dir}/coordination_analysis"
        if [ $? -ne 0 ]; then echo "!!! 配位構造分析でエラーが発生しました。"; exit 1; fi
        echo "--- 配位構造分析が正常に完了しました。"

        echo ""
        echo "--- グループ '${group_name}' の全ての分析が正常に完了しました。 ---"

    } > "${log_file}" 2>&1
}


# --- ジョブ管理ロジック (この下は変更不要) ---

echo "複数の単独グループ分析を開始します..."
echo "最大並列実行数: ${MAX_CONCURRENT_JOBS}"
echo "結果出力ベース: ${RESULTS_BASE_DIR}"
echo "--------------------------------------------------"

mkdir -p "${RESULTS_BASE_DIR}"

# 定義された各グループに対してループ処理
for group in "${!ANALYSIS_GROUPS[@]}"; do
    # 実行中のジョブ数が最大数に達しているかチェック
    while [[ $(jobs -r -p | wc -l) -ge $MAX_CONCURRENT_JOBS ]]; do
        echo "最大並列実行数に達しました。空きができるまで待機します..."
        # いずれかのバックグラウンドジョブが終了するまで待つ
        wait -n
    done

    echo "=> '${group}' の分析をバックグラウンドで開始します。"
    # run_analysis_group 関数をバックグラウンドで実行
    run_analysis_group "${group}" "${ANALYSIS_GROUPS[$group]}" &
    
    sleep 1 # ログが混ざらないように少し待機
done

# 全てのバックグラウンドジョブが終了するのを待つ
echo "全ての分析ジョブを開始しました。完了まで待機します..."
wait
echo "========================================================================"
echo "全ての分析が完了しました。"
echo "========================================================================"