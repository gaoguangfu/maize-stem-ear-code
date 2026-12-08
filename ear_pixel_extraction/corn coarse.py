import os
import cv2
import numpy as np
import pandas as pd
import shutil
from collections import defaultdict
from scipy.ndimage import binary_fill_holes


# =========================
# 1️⃣ 最大连通域
# =========================
def keep_largest_region(binary_img):
    img = (binary_img * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img)

    if num_labels <= 1:
        return np.zeros_like(binary_img)

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)


# =========================
# 2️⃣ PCA对齐（增强稳定性）
# =========================
def rotate_to_axis(img):
    y, x = np.where(img > 0)
    pts = np.column_stack((x, y))

    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    _, eigvecs = np.linalg.eigh(cov)

    angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))

    h, w = img.shape
    M = cv2.getRotationMatrix2D(tuple(mean), angle, 1.0)

    return cv2.warpAffine(img.astype(np.uint8), M, (w, h),
                          flags=cv2.INTER_NEAREST,
                          borderValue=0)


# =========================
# 3️⃣ ⭐最优直径方法（核心）
# =========================
def compute_diameter(binary):
    """
    距离变换法：
    最大内切圆直径
    """
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return 2 * np.max(dist)


# =========================
# 4️⃣ 可视化（标注最大内切圆）
# =========================
def visualize(binary, save_path):
    vis = cv2.cvtColor((binary * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    minVal, maxVal, minLoc, maxLoc = cv2.minMaxLoc(dist)

    center = maxLoc
    radius = int(maxVal)

    # 最大内切圆
    cv2.circle(vis, center, radius, (0, 255, 255), 2)
    cv2.circle(vis, center, 3, (0, 0, 255), -1)

    cv2.putText(vis,
                f"D={2*maxVal:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2)

    cv2.imwrite(save_path, vis)


# =========================
# 5️⃣ 分组逻辑（严格保持你的规则）
# =========================
def extract_group_name(filename):
    name = os.path.splitext(filename)[0]
    name = name.replace("_binary", "")

    parts = name.split("_")
    last = parts[-1]

    if last.isdigit():
        return "_".join(parts[:-1]) + "_" + last[:-1]

    return name


# =========================
# 6️⃣ 单图处理
# =========================
def process_image(path):
    img = cv2.imread(path, 0)
    _, binary = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)

    binary = keep_largest_region(binary)
    binary = binary_fill_holes(binary).astype(np.uint8)

    binary = rotate_to_axis(binary)

    diameter = compute_diameter(binary)

    return diameter, binary


# =========================
# 7️⃣ 批处理主函数
# =========================
def batch_process(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    results = []
    groups = defaultdict(list)

    for f in sorted(os.listdir(input_folder)):
        if not f.endswith((".png", ".jpg", ".bmp")):
            continue

        path = os.path.join(input_folder, f)
        group = extract_group_name(f)

        try:
            diameter, binary = process_image(path)

            # 可视化
            vis_path = os.path.join(output_folder, "vis_" + f)
            visualize(binary, vis_path)

            results.append({
                "filename": f,
                "group_name": group,
                "diameter": float(diameter),
                "status": "success"
            })

            groups[group].append(diameter)

            print(f"{f} -> D={diameter:.2f}")

        except Exception as e:
            results.append({
                "filename": f,
                "group_name": group,
                "diameter": 0,
                "status": str(e)
            })

    # =========================
    # 8️⃣ 分组平均
    # =========================
    avg_results = []

    for g, vals in groups.items():
        avg_results.append({
            "filename": g + "_AVG",
            "group_name": g,
            "diameter": float(np.mean(vals)),
            "status": "group_average"
        })

    # =========================
    # 9️⃣ 保存Excel
    # =========================
    df = pd.DataFrame(results + avg_results)
    df.to_excel(os.path.join(output_folder, "results.xlsx"), index=False)

    print("\n完成 ✔")
    print("分组数量:", len(groups))


# =========================
# 🔟 运行入口
# =========================
if __name__ == "__main__":
    batch_process(
        input_folder="predictions1/17/binary_images",
        output_folder="output_final4"
    )