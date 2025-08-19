#!/usr/bin/env python3
# slice_analysis.py
import os
import numpy as np
import torch
import tifffile as tiff
from skimage import measure
import cv2
import matplotlib.pyplot as plt
from networks.deepd3 import DeepD3
from medpy.metric import binary
from torchvision.transforms import functional as F
import argparse
from datetime import datetime
import json

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_path",
    type=str,
    default="../model/DeepD3_UAMT_v2/best_model.pth",
    help="半监督模型路径",
)
parser.add_argument(
    "--original_model_path",
    type=str,
    default="../model/DeepD3_Original/original_model.pth",
    help="原始DeepD3模型路径",
)
parser.add_argument(
    "--test_image", type=str, default="./data/test_images/x0.tif", help="测试图像路径"
)
parser.add_argument(
    "--output_path",
    type=str,
    default="./analysis_results",
    help="结果保存路径",
)
parser.add_argument(
    "--slices",
    type=str,
    default="8,13",
    help="要分析的切片索引，用逗号分隔",
)
parser.add_argument(
    "--gpu",
    type=str,
    default="cpu",
    help='GPU设备，可以是"cpu", "mps", 或者具体的GPU编号',
)
args = parser.parse_args()


def calculate_metrics(pred, gt):
    """计算分割性能指标"""
    metrics = {}

    # 确保预测和真值是二值的
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin = (gt > 0.5).astype(np.uint8)

    # 处理边缘情况
    if np.sum(gt_bin) == 0 and np.sum(pred_bin) == 0:
        metrics["dice"] = 1.0
        metrics["jaccard"] = 1.0
        metrics["precision"] = 1.0
        metrics["recall"] = 1.0
        return metrics

    if np.sum(gt_bin) == 0:
        metrics["dice"] = 0.0
        metrics["jaccard"] = 0.0
        metrics["precision"] = 0.0
        metrics["recall"] = 0.0
        return metrics

    try:
        # Dice系数
        metrics["dice"] = binary.dc(pred_bin, gt_bin)

        # Jaccard指数
        metrics["jaccard"] = binary.jc(pred_bin, gt_bin)

        # 精确度和召回率
        TP = np.sum(np.logical_and(pred_bin == 1, gt_bin == 1))
        FP = np.sum(np.logical_and(pred_bin == 1, gt_bin == 0))
        FN = np.sum(np.logical_and(pred_bin == 0, gt_bin == 1))

        metrics["precision"] = TP / (TP + FP) if (TP + FP) > 0 else 0
        metrics["recall"] = TP / (TP + FN) if (TP + FN) > 0 else 0

        # 添加Hausdorff距离
        if np.sum(pred_bin) > 0 and np.sum(gt_bin) > 0:
            metrics["hausdorff"] = binary.hd(pred_bin, gt_bin)
        else:
            metrics["hausdorff"] = float("inf")

    except Exception as e:
        print(f"计算指标时出错: {e}")
        metrics = {
            "dice": 0,
            "jaccard": 0,
            "precision": 0,
            "recall": 0,
            "hausdorff": float("inf"),
        }

    return metrics


def visualize_predictions(
    image,
    gt_dendrite,
    gt_spine,
    ssl_pred_dendrite,
    ssl_pred_spine,
    orig_pred_dendrite,
    orig_pred_spine,
    ssl_metrics_dendrite,
    ssl_metrics_spine,
    orig_metrics_dendrite,
    orig_metrics_spine,
    slice_idx,
    output_path,
):
    """可视化图像、真值和模型预测结果，并显示性能指标"""

    # 创建3行4列的图形
    plt.figure(figsize=(18, 12))

    # 第1行：原始图像和真值
    plt.subplot(3, 4, 1)
    plt.imshow(image, cmap="gray")
    plt.title(f"Original Image (Slice {slice_idx})")
    plt.axis("off")

    plt.subplot(3, 4, 2)
    plt.imshow(gt_dendrite, cmap="viridis")
    plt.title("GT Dendrite")
    plt.axis("off")

    plt.subplot(3, 4, 3)
    plt.imshow(gt_spine, cmap="plasma")
    plt.title("GT Spine")
    plt.axis("off")

    # 创建真值与原始图像的叠加图
    plt.subplot(3, 4, 4)
    overlay = np.copy(image)
    overlay = np.stack([overlay] * 3, axis=-1)
    overlay = overlay / overlay.max()  # 归一化到[0,1]

    # 添加树突（绿色）
    dendrite_mask = np.zeros_like(overlay)
    dendrite_mask[:, :, 1] = gt_dendrite

    # 添加棘突（红色）
    spine_mask = np.zeros_like(overlay)
    spine_mask[:, :, 0] = gt_spine

    # 混合
    alpha = 0.7
    overlay = cv2.addWeighted(overlay, 1, dendrite_mask, alpha, 0)
    overlay = cv2.addWeighted(overlay, 1, spine_mask, alpha, 0)
    plt.imshow(overlay)
    plt.title("GT Overlay")
    plt.axis("off")

    # 第2行：半监督模型预测
    plt.subplot(3, 4, 5)
    plt.imshow(ssl_pred_dendrite, cmap="viridis")
    plt.title(f'SSL Model - Dendrite\nDice: {ssl_metrics_dendrite["dice"]:.4f}')
    plt.axis("off")

    plt.subplot(3, 4, 6)
    plt.imshow(ssl_pred_spine, cmap="plasma")
    plt.title(f'SSL Model - Spine\nDice: {ssl_metrics_spine["dice"]:.4f}')
    plt.axis("off")

    # 半监督模型叠加图
    plt.subplot(3, 4, 7)
    overlay_ssl = np.copy(image)
    overlay_ssl = np.stack([overlay_ssl] * 3, axis=-1)
    overlay_ssl = overlay_ssl / overlay_ssl.max()

    # 添加预测的树突（绿色）
    dendrite_mask = np.zeros_like(overlay_ssl)
    dendrite_mask[:, :, 1] = ssl_pred_dendrite

    # 添加预测的棘突（红色）
    spine_mask = np.zeros_like(overlay_ssl)
    spine_mask[:, :, 0] = ssl_pred_spine

    # 混合
    overlay_ssl = cv2.addWeighted(overlay_ssl, 1, dendrite_mask, alpha, 0)
    overlay_ssl = cv2.addWeighted(overlay_ssl, 1, spine_mask, alpha, 0)
    plt.imshow(overlay_ssl)
    plt.title("SSL Model Predictions")
    plt.axis("off")

    # 半监督模型vs真值比较
    plt.subplot(3, 4, 8)
    comparison = np.copy(image)
    comparison = np.stack([comparison] * 3, axis=-1)
    comparison = comparison / comparison.max()

    # 真值树突轮廓（红色）
    gt_dendrite_bin = (gt_dendrite > 0.5).astype(np.uint8)
    gt_contours, _ = cv2.findContours(
        gt_dendrite_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(comparison, gt_contours, -1, (1, 0, 0), 1)

    # 半监督模型树突轮廓（绿色）
    ssl_dendrite_bin = (ssl_pred_dendrite > 0.5).astype(np.uint8)
    ssl_contours, _ = cv2.findContours(
        ssl_dendrite_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(comparison, ssl_contours, -1, (0, 1, 0), 1)

    plt.imshow(comparison)
    plt.title("SSL vs GT (Red: GT, Green: Pred)")
    plt.axis("off")

    # 第3行：原始模型预测
    plt.subplot(3, 4, 9)
    plt.imshow(orig_pred_dendrite, cmap="viridis")
    plt.title(f'Original Model - Dendrite\nDice: {orig_metrics_dendrite["dice"]:.4f}')
    plt.axis("off")

    plt.subplot(3, 4, 10)
    plt.imshow(orig_pred_spine, cmap="plasma")
    plt.title(f'Original Model - Spine\nDice: {orig_metrics_spine["dice"]:.4f}')
    plt.axis("off")

    # 原始模型叠加图
    plt.subplot(3, 4, 11)
    overlay_orig = np.copy(image)
    overlay_orig = np.stack([overlay_orig] * 3, axis=-1)
    overlay_orig = overlay_orig / overlay_orig.max()

    # 添加预测的树突（绿色）
    dendrite_mask = np.zeros_like(overlay_orig)
    dendrite_mask[:, :, 1] = orig_pred_dendrite

    # 添加预测的棘突（红色）
    spine_mask = np.zeros_like(overlay_orig)
    spine_mask[:, :, 0] = orig_pred_spine

    # 混合
    overlay_orig = cv2.addWeighted(overlay_orig, 1, dendrite_mask, alpha, 0)
    overlay_orig = cv2.addWeighted(overlay_orig, 1, spine_mask, alpha, 0)
    plt.imshow(overlay_orig)
    plt.title("Original Model Predictions")
    plt.axis("off")

    # 原始模型vs真值比较
    plt.subplot(3, 4, 12)
    comparison = np.copy(image)
    comparison = np.stack([comparison] * 3, axis=-1)
    comparison = comparison / comparison.max()

    # 真值树突轮廓（红色）
    cv2.drawContours(comparison, gt_contours, -1, (1, 0, 0), 1)

    # 原始模型树突轮廓（蓝色）
    orig_dendrite_bin = (orig_pred_dendrite > 0.5).astype(np.uint8)
    orig_contours, _ = cv2.findContours(
        orig_dendrite_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(comparison, orig_contours, -1, (0, 0, 1), 1)

    plt.imshow(comparison)
    plt.title("Original vs GT (Red: GT, Blue: Pred)")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=600)
    plt.close()


def create_error_heatmap(gt, pred, title, cmap="coolwarm"):
    """创建误差热图，显示真值和预测之间的差异"""
    error_map = np.abs(gt - pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(error_map, cmap=cmap)
    plt.colorbar(label="Error Magnitude")
    plt.title(title)
    plt.axis("off")

    return plt.gcf()


def analyze_slices():
    # 设置设备
    device = torch.device("cpu")
    if args.gpu == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("使用 Apple MPS 加速")
    elif args.gpu != "cpu" and torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用 CUDA 加速")
    else:
        print("使用 CPU 运行")

    # 创建输出目录
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # 加载模型
    print(f"从以下路径加载半监督模型: {args.model_path}")
    ssl_model = DeepD3(has_dropout=False)
    ssl_model.load_state_dict(torch.load(args.model_path, map_location=device))
    ssl_model.to(device)
    ssl_model.eval()

    print(f"从以下路径加载原始模型: {args.original_model_path}")
    orig_model = DeepD3(has_dropout=False)
    orig_model.load_state_dict(
        torch.load(args.original_model_path, map_location=device)
    )
    orig_model.to(device)
    orig_model.eval()

    # 解析切片索引
    target_slices = [int(s.strip()) for s in args.slices.split(",")]
    print(f"分析切片: {target_slices}")

    # 加载测试图像
    print(f"加载测试图像: {args.test_image}")
    try:
        test_img = tiff.imread(args.test_image)
        print(f"图像已加载。形状: {test_img.shape}")
    except Exception as e:
        print(f"加载图像出错: {e}")
        return

    # 检查图像维度
    if test_img.ndim == 3:  # 单个2D图像，带有通道
        print("处理单个具有多个通道的2D图像")
        is_3d = False
        max_slice = 0
    elif test_img.ndim == 4:  # 3D图像，带有切片和通道
        print("处理3D图像")
        is_3d = True
        max_slice = test_img.shape[0] - 1
    else:
        print(f"不支持的图像格式，维度: {test_img.ndim}")
        return

    # 确保目标切片有效
    valid_slices = []
    for z in target_slices:
        if is_3d and (z < 0 or z > max_slice):
            print(f"警告: 切片 {z} 超出范围 (0-{max_slice})")
        else:
            valid_slices.append(z)

    if not valid_slices:
        print("没有有效的切片可分析")
        return

    # 准备结果数据
    results = {
        "image_name": os.path.basename(args.test_image),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "slice_metrics": {},
    }

    # 处理每个切片
    for z in valid_slices:
        print(f"\n处理切片 {z}")

        # 获取切片
        if is_3d:
            slice_img = test_img[z]
            image = slice_img[0]
            gt_dendrite = slice_img[1]
            gt_spine = slice_img[2]
        else:
            # 2D图像（单个切片）
            image = test_img[0]
            gt_dendrite = test_img[1]
            gt_spine = test_img[2]

        # 图像归一化
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)

        # 处理真值标签
        gt_dendrite = (gt_dendrite > 0).astype(np.float32)
        gt_spine = (gt_spine > 0).astype(np.float32)

        # 跳过没有标签的切片
        if np.sum(gt_dendrite) == 0 and np.sum(gt_spine) == 0:
            print(f"切片 {z} 没有标签，跳过")
            continue

        # 保存原始尺寸
        original_h, original_w = image.shape

        # 准备输入 - 调整为128x128作为模型输入
        input_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
        input_tensor = F.resize(input_tensor, [128, 128])
        input_tensor = input_tensor.to(device)

        # 模型推理 - 半监督模型
        with torch.no_grad():
            ssl_pred_dendrite, ssl_pred_spine = ssl_model(input_tensor)

        # 模型推理 - 原始模型
        with torch.no_grad():
            orig_pred_dendrite, orig_pred_spine = orig_model(input_tensor)

        # 转回numpy并调整回原始尺寸
        ssl_pred_dendrite = ssl_pred_dendrite.squeeze().cpu().numpy()
        ssl_pred_spine = ssl_pred_spine.squeeze().cpu().numpy()

        # 检查是否需要将预测调整回原始尺寸
        if ssl_pred_dendrite.shape != (original_h, original_w):
            ssl_pred_dendrite_resized = cv2.resize(
                ssl_pred_dendrite, (original_w, original_h)
            )
            ssl_pred_spine_resized = cv2.resize(
                ssl_pred_spine, (original_w, original_h)
            )
        else:
            ssl_pred_dendrite_resized = ssl_pred_dendrite
            ssl_pred_spine_resized = ssl_pred_spine

        orig_pred_dendrite = orig_pred_dendrite.squeeze().cpu().numpy()
        orig_pred_spine = orig_pred_spine.squeeze().cpu().numpy()

        if orig_pred_dendrite.shape != (original_h, original_w):
            orig_pred_dendrite_resized = cv2.resize(
                orig_pred_dendrite, (original_w, original_h)
            )
            orig_pred_spine_resized = cv2.resize(
                orig_pred_spine, (original_w, original_h)
            )
        else:
            orig_pred_dendrite_resized = orig_pred_dendrite
            orig_pred_spine_resized = orig_pred_spine

        # 计算指标
        ssl_metrics_dendrite = calculate_metrics(ssl_pred_dendrite_resized, gt_dendrite)
        ssl_metrics_spine = calculate_metrics(ssl_pred_spine_resized, gt_spine)

        orig_metrics_dendrite = calculate_metrics(
            orig_pred_dendrite_resized, gt_dendrite
        )
        orig_metrics_spine = calculate_metrics(orig_pred_spine_resized, gt_spine)

        # 打印该切片的指标
        print(f"\n切片 {z} 指标:")
        print("半监督模型:")
        print(
            f"  树突: Dice={ssl_metrics_dendrite['dice']:.4f}, Jaccard={ssl_metrics_dendrite['jaccard']:.4f}"
        )
        print(
            f"  棘突: Dice={ssl_metrics_spine['dice']:.4f}, Jaccard={ssl_metrics_spine['jaccard']:.4f}"
        )

        print("原始模型:")
        print(
            f"  树突: Dice={orig_metrics_dendrite['dice']:.4f}, Jaccard={orig_metrics_dendrite['jaccard']:.4f}"
        )
        print(
            f"  棘突: Dice={orig_metrics_spine['dice']:.4f}, Jaccard={orig_metrics_spine['jaccard']:.4f}"
        )

        # 计算改进幅度
        dendrite_dice_diff = (
            ssl_metrics_dendrite["dice"] - orig_metrics_dendrite["dice"]
        )
        dendrite_status = "改进了" if dendrite_dice_diff > 0 else "降低了"

        spine_dice_diff = ssl_metrics_spine["dice"] - orig_metrics_spine["dice"]
        spine_status = "改进了" if spine_dice_diff > 0 else "降低了"

        print(f"性能对比:")
        print(
            f"  树突分割: 半监督模型比原始模型{dendrite_status} {abs(dendrite_dice_diff)*100:.2f}% 的Dice"
        )
        print(
            f"  棘突分割: 半监督模型比原始模型{spine_status} {abs(spine_dice_diff)*100:.2f}% 的Dice"
        )

        # 保存该切片的指标
        results["slice_metrics"][f"slice_{z}"] = {
            "semi_supervised": {
                "dendrite": ssl_metrics_dendrite,
                "spine": ssl_metrics_spine,
            },
            "original": {
                "dendrite": orig_metrics_dendrite,
                "spine": orig_metrics_spine,
            },
            "improvement": {
                "dendrite_dice": float(dendrite_dice_diff),
                "spine_dice": float(spine_dice_diff),
            },
        }

        # 创建可视化图像
        vis_path = os.path.join(args.output_path, f"slice_{z}_comparison.png")
        visualize_predictions(
            image,
            gt_dendrite,
            gt_spine,
            ssl_pred_dendrite_resized,
            ssl_pred_spine_resized,
            orig_pred_dendrite_resized,
            orig_pred_spine_resized,
            ssl_metrics_dendrite,
            ssl_metrics_spine,
            orig_metrics_dendrite,
            orig_metrics_spine,
            z,
            vis_path,
        )
        print(f"可视化结果已保存到 {vis_path}")

        # 创建树突误差热图
        ssl_error_heatmap = create_error_heatmap(
            gt_dendrite,
            ssl_pred_dendrite_resized,
            f"SSL Model Dendrite Error (Slice {z})",
        )
        ssl_error_path = os.path.join(
            args.output_path, f"slice_{z}_ssl_dendrite_error.png"
        )
        ssl_error_heatmap.savefig(ssl_error_path, dpi=150)
        plt.close(ssl_error_heatmap)

        orig_error_heatmap = create_error_heatmap(
            gt_dendrite,
            orig_pred_dendrite_resized,
            f"Original Model Dendrite Error (Slice {z})",
        )
        orig_error_path = os.path.join(
            args.output_path, f"slice_{z}_orig_dendrite_error.png"
        )
        orig_error_heatmap.savefig(orig_error_path, dpi=150)
        plt.close(orig_error_heatmap)

        # 创建棘突误差热图
        ssl_spine_error_heatmap = create_error_heatmap(
            gt_spine, ssl_pred_spine_resized, f"SSL Model Spine Error (Slice {z})"
        )
        ssl_spine_error_path = os.path.join(
            args.output_path, f"slice_{z}_ssl_spine_error.png"
        )
        ssl_spine_error_heatmap.savefig(ssl_spine_error_path, dpi=150)
        plt.close(ssl_spine_error_heatmap)

        orig_spine_error_heatmap = create_error_heatmap(
            gt_spine, orig_pred_spine_resized, f"Original Model Spine Error (Slice {z})"
        )
        orig_spine_error_path = os.path.join(
            args.output_path, f"slice_{z}_orig_spine_error.png"
        )
        orig_spine_error_heatmap.savefig(orig_spine_error_path, dpi=150)
        plt.close(orig_spine_error_heatmap)

    # 计算所有分析切片的平均指标
    if results["slice_metrics"]:
        ssl_dendrite_dice = [
            results["slice_metrics"][s]["semi_supervised"]["dendrite"]["dice"]
            for s in results["slice_metrics"]
        ]
        ssl_spine_dice = [
            results["slice_metrics"][s]["semi_supervised"]["spine"]["dice"]
            for s in results["slice_metrics"]
        ]

        orig_dendrite_dice = [
            results["slice_metrics"][s]["original"]["dendrite"]["dice"]
            for s in results["slice_metrics"]
        ]
        orig_spine_dice = [
            results["slice_metrics"][s]["original"]["spine"]["dice"]
            for s in results["slice_metrics"]
        ]

        results["average_metrics"] = {
            "semi_supervised": {
                "dendrite_dice": float(np.mean(ssl_dendrite_dice)),
                "spine_dice": float(np.mean(ssl_spine_dice)),
            },
            "original": {
                "dendrite_dice": float(np.mean(orig_dendrite_dice)),
                "spine_dice": float(np.mean(orig_spine_dice)),
            },
            "improvement": {
                "dendrite_dice": float(
                    np.mean(ssl_dendrite_dice) - np.mean(orig_dendrite_dice)
                ),
                "spine_dice": float(np.mean(ssl_spine_dice) - np.mean(orig_spine_dice)),
            },
        }

        # 打印平均指标
        print("\n所有分析切片的平均指标:")
        print(
            f"半监督模型 - 树突 Dice: {results['average_metrics']['semi_supervised']['dendrite_dice']:.4f}"
        )
        print(
            f"半监督模型 - 棘突 Dice: {results['average_metrics']['semi_supervised']['spine_dice']:.4f}"
        )
        print(
            f"原始模型 - 树突 Dice: {results['average_metrics']['original']['dendrite_dice']:.4f}"
        )
        print(
            f"原始模型 - 棘突 Dice: {results['average_metrics']['original']['spine_dice']:.4f}"
        )

        dendrite_improvement = results["average_metrics"]["improvement"][
            "dendrite_dice"
        ]
        spine_improvement = results["average_metrics"]["improvement"]["spine_dice"]

        dendrite_status = "改进了" if dendrite_improvement > 0 else "降低了"
        spine_status = "改进了" if spine_improvement > 0 else "降低了"

        print(
            f"整体树突分割: 半监督模型比原始模型{dendrite_status} {abs(dendrite_improvement)*100:.2f}% 的Dice"
        )
        print(
            f"整体棘突分割: 半监督模型比原始模型{spine_status} {abs(spine_improvement)*100:.2f}% 的Dice"
        )

    # 保存结果到JSON
    results_path = os.path.join(args.output_path, "slice_analysis_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存到 {results_path}")

    # 创建汇总可视化
    if results["slice_metrics"]:
        # 准备柱状图数据
        slices = list(results["slice_metrics"].keys())
        ssl_dendrite_values = [
            results["slice_metrics"][s]["semi_supervised"]["dendrite"]["dice"]
            for s in slices
        ]
        orig_dendrite_values = [
            results["slice_metrics"][s]["original"]["dendrite"]["dice"] for s in slices
        ]
        ssl_spine_values = [
            results["slice_metrics"][s]["semi_supervised"]["spine"]["dice"]
            for s in slices
        ]
        orig_spine_values = [
            results["slice_metrics"][s]["original"]["spine"]["dice"] for s in slices
        ]

        # X轴切片索引
        slice_indices = [int(s.split("_")[1]) for s in slices]

        # 创建树突比较图
        plt.figure(figsize=(12, 6))
        bar_width = 0.35
        index = np.arange(len(slice_indices))

        plt.bar(index, ssl_dendrite_values, bar_width, label="SSL Model")
        plt.bar(
            index + bar_width, orig_dendrite_values, bar_width, label="Original Model"
        )

        plt.xlabel("Slice Index")
        plt.ylabel("Dice Coefficient")
        plt.title("Dendrite Segmentation Performance Comparison")
        plt.xticks(index + bar_width / 2, slice_indices)
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        dendrite_chart_path = os.path.join(
            args.output_path, "dendrite_performance_comparison.png"
        )
        plt.savefig(dendrite_chart_path, dpi=150)
        plt.close()

        # 创建棘突比较图
        plt.figure(figsize=(12, 6))

        plt.bar(index, ssl_spine_values, bar_width, label="SSL Model")
        plt.bar(index + bar_width, orig_spine_values, bar_width, label="Original Model")

        plt.xlabel("Slice Index")
        plt.ylabel("Dice Coefficient")
        plt.title("Spine Segmentation Performance Comparison")
        plt.xticks(index + bar_width / 2, slice_indices)
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.7)

        spine_chart_path = os.path.join(
            args.output_path, "spine_performance_comparison.png"
        )
        plt.savefig(spine_chart_path, dpi=150)
        plt.close()

        print(f"汇总比较图表已保存到 {args.output_path}")


if __name__ == "__main__":
    analyze_slices()
