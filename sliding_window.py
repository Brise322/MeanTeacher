# sliding_window.py
import numpy as np
import torch
import math


def process_image_with_sliding_window(
    model, image, window_size=128, stride=64, overlap_weight=True, device=None
):
    """
    使用滑动窗口处理图像，保持高分辨率

    参数:
    - model: 模型
    - image: 输入图像 (H, W)
    - window_size: 窗口大小
    - stride: 步长
    - overlap_weight: 是否使用加权平均处理重叠区域
    - device: 计算设备

    返回:
    - result_dendrite, result_spine: 处理结果
    """
    h, w = image.shape

    # 初始化结果数组和计数数组
    result_dendrite = np.zeros((h, w), dtype=np.float32)
    result_spine = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    # 计算需要处理的滑动窗口数量
    nx = max(1, math.ceil((w - window_size) / stride) + 1)
    ny = max(1, math.ceil((h - window_size) / stride) + 1)

    # 滑动窗口处理
    for iy in range(ny):
        for ix in range(nx):
            # 计算当前窗口的左上角坐标
            y = min(iy * stride, h - window_size) if h > window_size else 0
            x = min(ix * stride, w - window_size) if w > window_size else 0

            # 提取当前窗口区域
            patch_h = min(window_size, h)
            patch_w = min(window_size, w)
            patch = image[y : y + patch_h, x : x + patch_w]

            # 如果patch尺寸小于window_size，需要padding
            if patch.shape[0] < window_size or patch.shape[1] < window_size:
                temp_patch = np.zeros((window_size, window_size), dtype=patch.dtype)
                temp_patch[: patch.shape[0], : patch.shape[1]] = patch
                patch = temp_patch

            # 转为张量
            patch_tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0)
            if device is not None:
                patch_tensor = patch_tensor.to(device)

            # 模型推理
            with torch.no_grad():
                pred_dendrite, pred_spine = model(patch_tensor)

            # 转回numpy
            pred_dendrite = pred_dendrite.squeeze().cpu().numpy()
            pred_spine = pred_spine.squeeze().cpu().numpy()

            # 如果使用了padding，只取有效部分
            pred_dendrite = pred_dendrite[:patch_h, :patch_w]
            pred_spine = pred_spine[:patch_h, :patch_w]

            # 创建权重矩阵(可选)，使重叠区域平滑过渡
            if overlap_weight:
                weight = np.ones((patch_h, patch_w), dtype=np.float32)
                # 简单的线性权重，中心权重大，边缘权重小
                if patch_h > 1 and patch_w > 1:  # 确保不是单像素
                    y_weight = np.minimum(
                        np.arange(patch_h), np.arange(patch_h - 1, -1, -1)
                    ) / (patch_h / 2)
                    x_weight = np.minimum(
                        np.arange(patch_w), np.arange(patch_w - 1, -1, -1)
                    ) / (patch_w / 2)
                    weight = np.outer(y_weight, x_weight)

                # 应用权重
                result_dendrite[y : y + patch_h, x : x + patch_w] += (
                    pred_dendrite * weight
                )
                result_spine[y : y + patch_h, x : x + patch_w] += pred_spine * weight
                count[y : y + patch_h, x : x + patch_w] += weight
            else:
                # 不使用权重，直接累加
                result_dendrite[y : y + patch_h, x : x + patch_w] += pred_dendrite
                result_spine[y : y + patch_h, x : x + patch_w] += pred_spine
                count[y : y + patch_h, x : x + patch_w] += 1

    # 计算平均值
    mask = count > 0
    result_dendrite[mask] = result_dendrite[mask] / count[mask]
    result_spine[mask] = result_spine[mask] / count[mask]

    return result_dendrite, result_spine
