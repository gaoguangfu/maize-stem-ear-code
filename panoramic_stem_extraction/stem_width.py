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

    angle = (-angle + 90.0) % 180.0 - 90.0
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
def panorama_diameter(aligned):
    """Median foreground span in the central fifth of the upright panorama stem."""
    height = aligned.shape[0]
    band_height = max(1, round(height * 0.2))
    start = (height - band_height) // 2
    widths = []
    for row in aligned[start:start + band_height]:
        xs = np.flatnonzero(row)
        if xs.size:
            widths.append(int(xs[-1] - xs[0] + 1))
    return float(np.median(widths)) if widths else 0.0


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
