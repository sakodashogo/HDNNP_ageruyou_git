import numpy as np

def check_npz_file(file_path):
    print(f"\nChecking: {file_path}")
    data = np.load(file_path, allow_pickle=True)  # allow_pickle=True は object型確認に必要
    for key in data.keys():
        value = data[key]
        print(f"{key}: {value.shape} - dtype: {value.dtype}")
        # 先頭の5要素を確認（リストが混入しているかを確認）
        if value.ndim > 1:
            print(f"First row sample: {value[0]}")
        elif value.ndim == 1:
            print(f"Values sample: {value[:5]}")
        else:  # スカラー (0次元) の場合
            print(f"Scalar value: {value}")

# チェックするファイルパスを指定
npz_files = [
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka/data/processed/111_Pt1_Al_Al1_02.npz",
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka/data/processed/111_Pt1_Al_Al2_02.npz",
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka_zennkouzou/data/processed/111_Pt1_Al_Al1_02_frame0.npz",
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka_zennkouzou/data/processed/111_Pt1_Al_Al2_02_frame0.npz",
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka_zennkouzou/data/processed/111_Pt1_Al_Al2_02_frame1.npz",
    "/home/sakoda/HDNNP_FORCE_PYTORCH/0510_kairyou_kousokuka_zennkouzou/data/processed/111_Pt1_Al_Al2_02_frame2.npz"
]

for file_path in npz_files:
    check_npz_file(file_path)
