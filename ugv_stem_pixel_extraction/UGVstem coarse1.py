import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes
from collections import defaultdict


# =========================
# 裁剪
# =========================
def crop_to_content(img):
    rows = np.any(img == 1, axis=1)
    cols = np.any(img == 1, axis=0)

    if not rows.any() or not cols.any():
        return np.zeros((1, 1), dtype=np.uint8)

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    size = max(ymax - ymin + 1, xmax - xmin + 1)
    cy = (ymin + ymax) // 2
    cx = (xmin + xmax) // 2

    return img[
        max(0, cy - size // 2): min(img.shape[0], cy + (size + 1) // 2),
        max(0, cx - size // 2): min(img.shape[1], cx + (size + 1) // 2)
    ]


# =========================
# 最大连通域
# =========================
def keep_largest_region(binary_img):
    img = (binary_img * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img)

    if num_labels <= 1:
        return np.zeros_like(binary_img)

    max_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    result = np.zeros_like(binary_img)
    result[labels == max_label] = 1

    return result


# =========================
# PCA旋转
# =========================
def pca_rotate(img):
    coords = np.column_stack(np.where(img > 0))

    if len(coords) < 10:
        return img

    mean, eigenvectors = cv2.PCACompute(coords.astype(np.float32), mean=None)

    angle = np.arctan2(
        eigenvectors[0, 1],
        eigenvectors[0, 0]
    ) * 180 / np.pi

    h, w = img.shape
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int(w * cos + h * sin)
    new_h = int(h * cos + w * sin)

    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(
        img,
        M,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST
    )

    return rotated


def save_diameter_visual(img, start, end, save_path):
    # 灰度图转RGB
    vis = np.stack([img * 255] * 3, axis=-1).astype(np.uint8)

    # 仅选取采集区域内的目标像素
    sampling_mask = np.zeros_like(img, dtype=bool)
    sampling_mask[start:end, :] = img[start:end, :] > 0

    # 将目标区域标为深红色
    vis[sampling_mask] = [180, 0, 0]

    plt.figure(figsize=(5, 5))
    plt.imshow(vis)
    plt.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close()

# =========================
# 距离变换直径计算
# =========================
def compute_diameter(rotated_img, save_vis_path=None):
    h = rotated_img.shape[0]

    # =========================
    # 中间20%作为采集区域
    # =========================
    sample_ratio = 0.2
    sample_rows = int(h * sample_ratio / 2)
    center = h // 2

    start = max(0, center - sample_rows)
    end = min(h, center + sample_rows)

    # =========================
    # 距离变换
    # =========================
    dist_map = cv2.distanceTransform(
        rotated_img.astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    # =========================
    # 仅使用采集区域
    # =========================
    sampled = dist_map[start:end, :]
    valid = sampled[sampled > 0]

    if len(valid) == 0:
        if save_vis_path is not None:
            os.makedirs(os.path.dirname(save_vis_path), exist_ok=True)

            save_diameter_visual(
                rotated_img,
                start,
                end,
                save_vis_path
            )

        return 0

    # =========================
    # 半径 × 2 = 直径
    # =========================
    diameters = valid * 2

    # =========================
    # 去除两端10%的极端值
    # =========================
    low = np.percentile(diameters, 10)
    high = np.percentile(diameters, 90)

    filtered = diameters[
        (diameters >= low) &
        (diameters <= high)
    ]

    if len(filtered) == 0:
        if save_vis_path is not None:
            os.makedirs(os.path.dirname(save_vis_path), exist_ok=True)

            save_diameter_visual(
                rotated_img,
                start,
                end,
                save_vis_path
            )

        return 0

    # =========================
    # 平均直径
    # =========================
    result = int(np.ceil(np.mean(filtered)))

    # =========================
    # 保存采集区域标红图
    # =========================
    if save_vis_path is not None:
        os.makedirs(os.path.dirname(save_vis_path), exist_ok=True)

        save_diameter_visual(
            rotated_img,
            start,
            end,
            save_vis_path
        )

    return result


# =========================
# 单图处理
# =========================
def process_image(img_path, vis_dir):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    # =========================
    # 二值化
    # =========================
    img = (img > 0).astype(np.uint8)

    # =========================
    # 保留最大连通区域
    # =========================
    img = keep_largest_region(img)

    # =========================
    # 闭运算
    # =========================
    kernel = np.ones((5, 5), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

    # =========================
    # 填充内部空洞
    # =========================
    img = binary_fill_holes(img).astype(np.uint8)

    # =========================
    # PCA旋转
    # =========================
    img = pca_rotate(img)

    # =========================
    # 裁剪
    # =========================
    img = crop_to_content(img)

    # 再次填充空洞
    img = binary_fill_holes(img).astype(np.uint8)

    # =========================
    # 可视化保存路径
    # =========================
    base_name = os.path.basename(img_path).rsplit('.', 1)[0]
    vis_path = os.path.join(vis_dir, base_name + "_vis.png")

    # =========================
    # 计算平均像素宽度
    # =========================
    avg_pixel = compute_diameter(img, save_vis_path=vis_path)

    return avg_pixel


# =========================
# 分组统计
# =========================
def calculate_group_statistics(results_data):
    groups = defaultdict(list)

    for d in results_data:
        if d['status'] == 'success':
            groups[d['group_name']].append(d)

    group_averages = []

    for group_name, data in groups.items():
        avg = sum(d['平均像素数'] for d in data) / len(data)

        group_averages.append({
            '文件名': f"{group_name} (n={len(data)})",
            'group_name': group_name,
            '平均像素数': int(np.ceil(avg)),
            'status': 'group_average',
            'sample_count': len(data)
        })

    return group_averages


# =========================
# 主程序
# =========================
if __name__ == "__main__":

    # =========================
    # 输入文件夹
    # =========================
    input_dir = r'output/mask'

    # =========================
    # 可视化输出文件夹
    # =========================
    vis_dir = 'output/ugv_visualizations'

    # =========================
    # Excel输出路径
    # =========================
    output_excel = "output/results_opt.xlsx"

    # 创建可视化文件夹
    os.makedirs(vis_dir, exist_ok=True)

    # =========================
    # 获取所有图像
    # =========================
    files = sorted([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(
            (
                '.png',
                '.jpg',
                '.jpeg',
                '.bmp',
                '.tif',
                '.tiff'
            )
        )
    ])

    results = []
    group_counts = defaultdict(int)

    # =========================
    # 逐张处理
    # =========================
    for i, filename in enumerate(files):
        path = os.path.join(input_dir, filename)

        # =========================
        # 每4张图一组
        # =========================
        group_id = i // 4 + 1
        group_name = f"group_{group_id}"

        # =========================
        # 处理图像
        # =========================
        avg = process_image(path, vis_dir)

        if avg is not None:
            status = "success"
        else:
            avg = 0
            status = "failed"

        results.append({
            "文件名": filename,
            "group_name": group_name,
            "平均像素数": avg,
            "status": status
        })

        group_counts[group_name] += 1

        print(f"{filename} → {avg} ({group_name})")

    # =========================
    # 分组平均
    # =========================
    group_avg = calculate_group_statistics(results)

    df1 = pd.DataFrame(results)
    df2 = pd.DataFrame(group_avg)

    # =========================
    # 保存Excel
    # =========================
    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        df1.to_excel(
            writer,
            sheet_name='原始结果',
            index=False
        )

        if not df2.empty:
            df2.to_excel(
                writer,
                sheet_name='分组平均',
                index=False
            )

    print(f"\n主结果已保存: {output_excel}")

    # =========================
    # 单独保存分组平均
    # =========================
    if not df2.empty:
        group_excel = output_excel.replace(
            ".xlsx",
            "_group_avg.xlsx"
        )

        group_csv = output_excel.replace(
            ".xlsx",
            "_group_avg.csv"
        )

        df2.to_excel(group_excel, index=False)

        df2.to_csv(
            group_csv,
            index=False,
            encoding='utf-8-sig'
        )

        print("\n分组平均已单独保存:")
        print(f"  Excel: {group_excel}")
        print(f"  CSV:   {group_csv}")

    # =========================
    # 输出统计
    # =========================
    print("\n分组统计:")

    for k, v in sorted(
        group_counts.items(),
        key=lambda x: int(x[0].split('_')[1])
    ):
        print(f"{k}: {v} 个")

    print("\n处理完成 ✅")