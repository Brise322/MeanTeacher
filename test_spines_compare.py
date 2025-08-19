# test_spines_compare.py

import os
import sys
import numpy as np
import torch
import tifffile as tiff
from skimage import measure
import cv2
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
from networks.deepd3 import DeepD3
from medpy.metric import binary
from torchvision.transforms import functional as F
import json
from datetime import datetime
import math  # math模块用于处理无穷值
from sliding_window import process_image_with_sliding_window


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
    "--test_path", type=str, default="./data/test_images", help="测试图像路径"
)
parser.add_argument(
    "--output_path",
    type=str,
    default="./data/test_results_comparison",
    help="结果保存路径",
)
parser.add_argument(
    "--gpu",
    type=str,
    default="0",
    help='GPU设备，可以是"cpu", "mps", 或者具体的GPU编号',
)
args = parser.parse_args()


def calculate_metrics(pred, gt):
    """计算分割性能指标"""
    metrics = {}

    # 确保预测和真值是二值的
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)

    # 避免空标签的情况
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
    except Exception as e:
        print(f"计算指标时出错: {e}")
        metrics = {"dice": 0, "jaccard": 0, "precision": 0, "recall": 0}

    return metrics


def create_error_heatmap(image, gt, pred, title, save_path):
    """创建误差热图显示预测与真值的差异"""
    plt.figure(figsize=(10, 8))

    # 创建误差图
    error_map = np.abs(gt.astype(np.float32) - pred.astype(np.float32))

    plt.imshow(error_map, cmap="hot")
    plt.colorbar(label="Error Magnitude")
    plt.title(title)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=600)
    plt.close()


def create_advanced_heatmap(image, gt, pred, title, save_path):
    """创建高级热图显示假阳性和假阴性"""
    plt.figure(figsize=(10, 8))

    # 从灰度图创建RGB图像
    if image.ndim == 2:
        base_img = np.stack([image] * 3, axis=-1)
        # 归一化到[0,1]
        if base_img.max() > 1:
            base_img = base_img / base_img.max()
    else:
        base_img = image.copy()

    # 二值化
    gt_bin = (gt > 0.5).astype(np.uint8)
    pred_bin = (pred > 0.5).astype(np.uint8)

    # 创建热图叠加层
    heatmap = np.zeros_like(base_img)

    # 红色表示假阳性(pred=1, gt=0)
    false_positives = np.logical_and(pred_bin == 1, gt_bin == 0)
    heatmap[false_positives, 0] = 1.0

    # 蓝色表示假阴性(pred=0, gt=1)
    false_negatives = np.logical_and(pred_bin == 0, gt_bin == 1)
    heatmap[false_negatives, 2] = 1.0

    # 绿色表示真阳性(pred=1, gt=1)
    true_positives = np.logical_and(pred_bin == 1, gt_bin == 1)
    heatmap[true_positives, 1] = 0.7

    # 透明度混合
    alpha = 0.6
    result = base_img.copy()
    mask = np.logical_or(false_positives, false_negatives)
    mask = np.logical_or(mask, true_positives)
    result[mask] = (1 - alpha) * base_img[mask] + alpha * heatmap[mask]

    # 添加真值轮廓
    gt_contours, _ = cv2.findContours(
        gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, gt_contours, -1, (1, 1, 0), 1)  # 黄色轮廓

    plt.imshow(result)
    plt.title(title)
    plt.axis("off")

    # 添加图例
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="red", label="False Positive"),
        Patch(facecolor="blue", label="False Negative"),
        Patch(facecolor="green", alpha=0.7, label="True Positive"),
        Patch(facecolor="yellow", label="GT Contour"),
    ]
    plt.legend(handles=legend_elements, loc="lower right", framealpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=600)
    plt.close()


def visualize_comparison(
    image,
    gt_dendrite,
    gt_spine,
    pred1_dendrite,
    pred1_spine,
    pred2_dendrite,
    pred2_spine,
    save_path,
    model1_name="Semi-supervised Model",
    model2_name="Original Model",
    has_ground_truth=True,
):
    """可视化原始图像、真值和两个模型的预测结果对比 - 改进版本，避免全图绿"""
    # 确保所有输入具有相同的尺寸
    h, w = image.shape

    # 创建更大的图像用于对比
    if has_ground_truth:
        plt.figure(figsize=(18, 12))

        # 原始图像
        plt.subplot(3, 3, 1)
        plt.imshow(image, cmap="gray")
        plt.title("Original Image")
        plt.axis("off")

        # 树突真值
        plt.subplot(3, 3, 2)
        plt.imshow(gt_dendrite, cmap="viridis")
        plt.title("Dendrite Ground Truth")
        plt.axis("off")

        # 棘突真值
        plt.subplot(3, 3, 3)
        plt.imshow(gt_spine, cmap="plasma")
        plt.title("Spine Ground Truth")
        plt.axis("off")

        # 模型1预测 - 树突
        plt.subplot(3, 3, 4)
        plt.imshow(pred1_dendrite, cmap="viridis")
        plt.title(f"{model1_name} - Dendrite Prediction")
        plt.axis("off")

        # 模型1预测 - 棘突
        plt.subplot(3, 3, 5)
        plt.imshow(pred1_spine, cmap="plasma")
        plt.title(f"{model1_name} - Spine Prediction")
        plt.axis("off")

        # 模型1树突对比 - 使用轮廓而不是填充
        plt.subplot(3, 3, 6)
        rgb_image = np.stack([image] * 3, axis=-1)
        if rgb_image.max() > 1:
            rgb_image = rgb_image / rgb_image.max()

        comparison = rgb_image.copy()

        # 二值化
        gt_bin = (gt_dendrite > 0.5).astype(np.uint8)
        pred1_bin = (pred1_dendrite > 0.5).astype(np.uint8)

        # 绘制真值轮廓(红色)
        gt_contours, _ = cv2.findContours(
            gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(comparison, gt_contours, -1, (1, 0, 0), 1)

        # 绘制预测轮廓(绿色)
        pred1_contours, _ = cv2.findContours(
            pred1_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(comparison, pred1_contours, -1, (0, 1, 0), 1)

        plt.imshow(comparison)
        plt.title(f"{model1_name} - Comparison\n(Red: GT, Green: Pred)")
        plt.axis("off")

        # 模型2预测 - 树突
        plt.subplot(3, 3, 7)
        plt.imshow(pred2_dendrite, cmap="viridis")
        plt.title(f"{model2_name} - Dendrite Prediction")
        plt.axis("off")

        # 模型2预测 - 棘突
        plt.subplot(3, 3, 8)
        plt.imshow(pred2_spine, cmap="plasma")
        plt.title(f"{model2_name} - Spine Prediction")
        plt.axis("off")

        # 模型2树突对比 - 使用轮廓
        plt.subplot(3, 3, 9)
        comparison = rgb_image.copy()

        # 二值化
        pred2_bin = (pred2_dendrite > 0.5).astype(np.uint8)

        # 绘制真值轮廓(红色)
        cv2.drawContours(comparison, gt_contours, -1, (1, 0, 0), 1)

        # 绘制预测轮廓(蓝色)
        pred2_contours, _ = cv2.findContours(
            pred2_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(comparison, pred2_contours, -1, (0, 0, 1), 1)

        plt.imshow(comparison)
        plt.title(f"{model2_name} - Comparison\n(Red: GT, Blue: Pred)")
        plt.axis("off")
    else:
        # 对于没有真值标注的图像，只展示原始图像和两个模型的预测结果
        plt.figure(figsize=(15, 10))

        # 原始图像
        plt.subplot(2, 3, 1)
        plt.imshow(image, cmap="gray")
        plt.title("Original Image")
        plt.axis("off")

        # 模型1预测 - 树突
        plt.subplot(2, 3, 2)
        plt.imshow(pred1_dendrite, cmap="viridis")
        plt.title(f"{model1_name} - Dendrite Prediction")
        plt.axis("off")

        # 模型1预测 - 棘突
        plt.subplot(2, 3, 3)
        plt.imshow(pred1_spine, cmap="plasma")
        plt.title(f"{model1_name} - Spine Prediction")
        plt.axis("off")

        # 为第二行留出空白
        plt.subplot(2, 3, 4)
        plt.axis("off")

        # 模型2预测 - 树突
        plt.subplot(2, 3, 5)
        plt.imshow(pred2_dendrite, cmap="viridis")
        plt.title(f"{model2_name} - Dendrite Prediction")
        plt.axis("off")

        # 模型2预测 - 棘突
        plt.subplot(2, 3, 6)
        plt.imshow(pred2_spine, cmap="plasma")
        plt.title(f"{model2_name} - Spine Prediction")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    # 如果有真值标注，创建热力图
    if has_ground_truth:
        error_map_path1 = save_path.replace(
            ".png", f"_{model1_name.replace(' ', '_')}_error_heatmap.png"
        )
        error_map_path2 = save_path.replace(
            ".png", f"_{model2_name.replace(' ', '_')}_error_heatmap.png"
        )

        create_error_heatmap(
            image,
            gt_dendrite,
            pred1_dendrite,
            f"{model1_name} - Error Heatmap\nBrighter = Higher Error",
            error_map_path1,
        )

        create_error_heatmap(
            image,
            gt_dendrite,
            pred2_dendrite,
            f"{model2_name} - Error Heatmap\nBrighter = Higher Error",
            error_map_path2,
        )

        # 创建高级热力图
        adv_map_path1 = save_path.replace(
            ".png", f"_{model1_name.replace(' ', '_')}_advanced_heatmap.png"
        )
        adv_map_path2 = save_path.replace(
            ".png", f"_{model2_name.replace(' ', '_')}_advanced_heatmap.png"
        )

        create_advanced_heatmap(
            image,
            gt_dendrite,
            pred1_dendrite,
            f"{model1_name} - Detection Analysis",
            adv_map_path1,
        )

        create_advanced_heatmap(
            image,
            gt_dendrite,
            pred2_dendrite,
            f"{model2_name} - Detection Analysis",
            adv_map_path2,
        )


def load_model(model_path, device):
    """加载DeepD3模型"""
    if not os.path.exists(model_path):
        print(f"找不到模型文件: {model_path}")
        return None

    model = DeepD3(has_dropout=False)

    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"成功加载模型: {model_path}")
    except Exception as e:
        print(f"加载模型出错: {e}")
        return None

    model.to(device)
    model.eval()
    return model


def test_spines_comparison():
    """比较半监督模型与原始DeepD3模型在测试集上的性能 - 改进版本，支持热力图"""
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

    # 加载两个模型
    ssl_model = load_model(args.model_path, device)
    original_model = load_model(args.original_model_path, device)

    if ssl_model is None or original_model is None:
        print("模型加载失败，请检查模型文件路径。")
        sys.exit(1)

    # 获取测试图像
    test_images = []
    for filename in os.listdir(args.test_path):
        if filename.endswith(".tif") or filename.endswith(".tiff"):
            test_images.append(os.path.join(args.test_path, filename))

    if len(test_images) == 0:
        print(f"在 {args.test_path} 中找不到测试图像.")
        sys.exit(1)

    print(f"找到 {len(test_images)} 张测试图像")

    # 存储有标注图像的指标
    ssl_metrics_dendrite = []
    ssl_metrics_spine = []
    original_metrics_dendrite = []
    original_metrics_spine = []
    image_names_with_gt = []

    for img_path in tqdm(test_images, desc="测试图像处理"):
        img_name = os.path.basename(img_path).split(".")[0]
        # 只有x0.tif有标注
        has_ground_truth = img_name.lower() == "x0"

        try:
            # 加载TIFF图像
            raw_image = tiff.imread(img_path)

            # 处理3D图像
            if raw_image.ndim == 4:  # ZxCxHxW
                # 可视化示例图像
                vis_saved = False

                for z in range(raw_image.shape[0]):
                    # 每隔5个切片处理一次，以节省时间
                    if (
                        z % 5 != 0 and z != raw_image.shape[0] - 1
                    ):  # 总是处理最后一个切片
                        continue

                    # 获取当前切片
                    image = raw_image[z, 0]  # 第一个通道是原图

                    # 归一化
                    image = (image - image.min()) / (image.max() - image.min() + 1e-6)

                    # 如果有真值标注
                    if has_ground_truth:
                        gt_dendrite = raw_image[z, 1]  # 第二个通道是树突标签
                        gt_spine = raw_image[z, 2]  # 第三个通道是棘突标签

                        # 设置阈值将标签二值化
                        gt_dendrite = (gt_dendrite > 0).astype(np.float32)
                        gt_spine = (gt_spine > 0).astype(np.float32)

                        # 跳过没有标签的切片
                        if np.sum(gt_dendrite) == 0 and np.sum(gt_spine) == 0:
                            continue
                    else:
                        # 对于没有标注的图像，创建空的标签
                        gt_dendrite = np.zeros_like(image, dtype=np.float32)
                        gt_spine = np.zeros_like(image, dtype=np.float32)

                    # 保存原始尺寸
                    original_h, original_w = image.shape

                    # 准备输入 - 调整为128x128
                    input_tensor = (
                        torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
                    )
                    input_tensor = F.resize(input_tensor, [128, 128])
                    input_tensor = input_tensor.to(device)

                    # 模型推理 - 半监督模型
                    with torch.no_grad():
                        ssl_pred_dendrite, ssl_pred_spine = ssl_model(input_tensor)

                    # 模型推理 - 原始模型
                    with torch.no_grad():
                        orig_pred_dendrite, orig_pred_spine = original_model(
                            input_tensor
                        )

                    # 转回numpy并调整回原始尺寸
                    ssl_pred_dendrite = ssl_pred_dendrite.squeeze().cpu().numpy()
                    ssl_pred_spine = ssl_pred_spine.squeeze().cpu().numpy()
                    ssl_pred_dendrite_resized = cv2.resize(
                        ssl_pred_dendrite, (original_w, original_h)
                    )
                    ssl_pred_spine_resized = cv2.resize(
                        ssl_pred_spine, (original_w, original_h)
                    )

                    orig_pred_dendrite = orig_pred_dendrite.squeeze().cpu().numpy()
                    orig_pred_spine = orig_pred_spine.squeeze().cpu().numpy()
                    orig_pred_dendrite_resized = cv2.resize(
                        orig_pred_dendrite, (original_w, original_h)
                    )
                    orig_pred_spine_resized = cv2.resize(
                        orig_pred_spine, (original_w, original_h)
                    )

                    # 如果有真值标注，计算指标
                    if has_ground_truth:
                        ssl_metrics_dendrite_item = calculate_metrics(
                            ssl_pred_dendrite_resized, gt_dendrite
                        )
                        ssl_metrics_spine_item = calculate_metrics(
                            ssl_pred_spine_resized, gt_spine
                        )

                        original_metrics_dendrite_item = calculate_metrics(
                            orig_pred_dendrite_resized, gt_dendrite
                        )
                        original_metrics_spine_item = calculate_metrics(
                            orig_pred_spine_resized, gt_spine
                        )

                        # 将该切片的指标添加到列表中
                        ssl_metrics_dendrite.append(ssl_metrics_dendrite_item)
                        ssl_metrics_spine.append(ssl_metrics_spine_item)
                        original_metrics_dendrite.append(original_metrics_dendrite_item)
                        original_metrics_spine.append(original_metrics_spine_item)
                        image_names_with_gt.append(f"{img_name}_slice_{z}")

                        # 打印该切片的指标
                        print(f"\n切片 {img_name}_slice_{z} 对比:")
                        print(
                            f"  半监督模型 - 树突: Dice={ssl_metrics_dendrite_item['dice']:.4f}, "
                            f"Jaccard={ssl_metrics_dendrite_item['jaccard']:.4f}"
                        )
                        print(
                            f"  原始模型 - 树突: Dice={original_metrics_dendrite_item['dice']:.4f}, "
                            f"Jaccard={original_metrics_dendrite_item['jaccard']:.4f}"
                        )

                        dendrite_dice_diff = (
                            ssl_metrics_dendrite_item["dice"]
                            - original_metrics_dendrite_item["dice"]
                        )
                        dendrite_better = (
                            "改进了" if dendrite_dice_diff > 0 else "降低了"
                        )
                        print(
                            f"  树突分割: 半监督模型比原始模型{dendrite_better} {abs(dendrite_dice_diff)*100:.2f}% 的Dice"
                        )

                    # 为每个切片生成可视化对比图（为每个图像至少保存一个结果）
                    if not vis_saved:
                        vis_path = os.path.join(
                            args.output_path, f"{img_name}_slice_{z}_comparison.png"
                        )
                        visualize_comparison(
                            image,
                            gt_dendrite,
                            gt_spine,
                            ssl_pred_dendrite_resized,
                            ssl_pred_spine_resized,
                            orig_pred_dendrite_resized,
                            orig_pred_spine_resized,
                            vis_path,
                            model1_name="Semi-supervised",
                            model2_name="Original",
                            has_ground_truth=has_ground_truth,
                        )
                        vis_saved = True
                        print(f"已保存 {img_name} 的切片 {z} 的可视化对比")

            # 处理2D图像
            elif raw_image.ndim == 3:  # CxHxW
                # 2D图像处理逻辑
                image = raw_image[0]

                # 归一化
                image = (image - image.min()) / (image.max() - image.min() + 1e-6)

                # 保存原始尺寸
                original_h, original_w = image.shape

                # 如果有真值标注
                if has_ground_truth:
                    gt_dendrite = raw_image[1]
                    gt_spine = raw_image[2]

                    # 处理真值标签
                    gt_dendrite = (gt_dendrite > 0).astype(np.float32)
                    gt_spine = (gt_spine > 0).astype(np.float32)
                else:
                    # 对于没有标注的图像，创建空的标签
                    gt_dendrite = np.zeros_like(image, dtype=np.float32)
                    gt_spine = np.zeros_like(image, dtype=np.float32)

                # 使用滑动窗口处理图像
                ssl_pred_dendrite_resized, ssl_pred_spine_resized = process_image_with_sliding_window(
                    ssl_model, image, window_size=128, stride=64, device=device
                )

                orig_pred_dendrite_resized, orig_pred_spine_resized = process_image_with_sliding_window(
                    original_model, image, window_size=128, stride=64, device=device
                )

                # 滑动窗口：
                # 1. 由于模型在128x128的patch上训练，但测试图像通常更大
                # 2. 滑动窗口将大图像分成多个重叠的小窗口(每个128x128像素)
                # 3. 每个窗口的预测结果会合并回原始图像
                # 4. 窗口之间有重叠(stride=64)，这有助于减少边界效应
                # 5. 对于重叠区域，可以使用平均或最大值等策略合并预测
                
                # 如果有真值标注，计算指标
                if has_ground_truth:
                    ssl_metrics_dendrite_item = calculate_metrics(
                        ssl_pred_dendrite_resized, gt_dendrite
                    )
                    ssl_metrics_spine_item = calculate_metrics(
                        ssl_pred_spine_resized, gt_spine
                    )
                    ssl_metrics_dendrite.append(ssl_metrics_dendrite_item)
                    ssl_metrics_spine.append(ssl_metrics_spine_item)

                    original_metrics_dendrite_item = calculate_metrics(
                        orig_pred_dendrite_resized, gt_dendrite
                    )
                    original_metrics_spine_item = calculate_metrics(
                        orig_pred_spine_resized, gt_spine
                    )
                    original_metrics_dendrite.append(original_metrics_dendrite_item)
                    original_metrics_spine.append(original_metrics_spine_item)
                    image_names_with_gt.append(img_name)

                    # 打印每个图像的指标对比
                    print(f"\n图像 {img_name} 对比:")
                    print(
                        f"  半监督模型 - 树突: Dice={ssl_metrics_dendrite_item['dice']:.4f}, "
                        f"Jaccard={ssl_metrics_dendrite_item['jaccard']:.4f}"
                    )
                    print(
                        f"  原始模型 - 树突: Dice={original_metrics_dendrite_item['dice']:.4f}, "
                        f"Jaccard={original_metrics_dendrite_item['jaccard']:.4f}"
                    )
                    print(
                        f"  半监督模型 - 棘突: Dice={ssl_metrics_spine_item['dice']:.4f}, "
                        f"Jaccard={ssl_metrics_spine_item['jaccard']:.4f}"
                    )
                    print(
                        f"  原始模型 - 棘突: Dice={original_metrics_spine_item['dice']:.4f}, "
                        f"Jaccard={original_metrics_spine_item['jaccard']:.4f}"
                    )

                    # 树突分割性能对比
                    dendrite_dice_diff = (
                        ssl_metrics_dendrite_item["dice"]
                        - original_metrics_dendrite_item["dice"]
                    )
                    dendrite_better = "改进了" if dendrite_dice_diff > 0 else "降低了"
                    print(
                        f"  树突分割: 半监督模型比原始模型{dendrite_better} {abs(dendrite_dice_diff)*100:.2f}% 的Dice"
                    )

                    # 棘突分割性能对比
                    spine_dice_diff = (
                        ssl_metrics_spine_item["dice"]
                        - original_metrics_spine_item["dice"]
                    )
                    spine_better = "改进了" if spine_dice_diff > 0 else "降低了"
                    print(
                        f"  棘突分割: 半监督模型比原始模型{spine_better} {abs(spine_dice_diff)*100:.2f}% 的Dice"
                    )
                else:
                    print(f"\n图像 {img_name} 没有标注，只进行可视化对比")

                # 可视化对比结果
                vis_path = os.path.join(args.output_path, f"{img_name}_comparison.png")
                visualize_comparison(
                    image,
                    gt_dendrite,
                    gt_spine,
                    ssl_pred_dendrite_resized,
                    ssl_pred_spine_resized,
                    orig_pred_dendrite_resized,
                    orig_pred_spine_resized,
                    vis_path,
                    model1_name="Semi-supervised",
                    model2_name="Original",
                    has_ground_truth=has_ground_truth,
                )
            else:
                print(f"不支持的图像格式: {img_path}, 形状: {raw_image.shape}")
                continue

        except Exception as e:
            print(f"处理图像 {img_path} 时出错: {e}")
            import traceback

            traceback.print_exc()

    # 计算平均指标，仅使用有标注的图像
    if ssl_metrics_dendrite:
        # 半监督模型平均指标
        avg_dice_ssl_dendrite = np.mean([m["dice"] for m in ssl_metrics_dendrite])
        avg_jaccard_ssl_dendrite = np.mean([m["jaccard"] for m in ssl_metrics_dendrite])
        avg_precision_ssl_dendrite = np.mean(
            [m["precision"] for m in ssl_metrics_dendrite]
        )
        avg_recall_ssl_dendrite = np.mean([m["recall"] for m in ssl_metrics_dendrite])

        avg_dice_ssl_spine = np.mean([m["dice"] for m in ssl_metrics_spine])
        avg_jaccard_ssl_spine = np.mean([m["jaccard"] for m in ssl_metrics_spine])
        avg_precision_ssl_spine = np.mean([m["precision"] for m in ssl_metrics_spine])
        avg_recall_ssl_spine = np.mean([m["recall"] for m in ssl_metrics_spine])

        # 原始模型平均指标
        avg_dice_orig_dendrite = np.mean([m["dice"] for m in original_metrics_dendrite])
        avg_jaccard_orig_dendrite = np.mean(
            [m["jaccard"] for m in original_metrics_dendrite]
        )
        avg_precision_orig_dendrite = np.mean(
            [m["precision"] for m in original_metrics_dendrite]
        )
        avg_recall_orig_dendrite = np.mean(
            [m["recall"] for m in original_metrics_dendrite]
        )

        avg_dice_orig_spine = np.mean([m["dice"] for m in original_metrics_spine])
        avg_jaccard_orig_spine = np.mean([m["jaccard"] for m in original_metrics_spine])
        avg_precision_orig_spine = np.mean(
            [m["precision"] for m in original_metrics_spine]
        )
        avg_recall_orig_spine = np.mean([m["recall"] for m in original_metrics_spine])

        # 性能对比
        dendrite_dice_improvement = (
            (
                (avg_dice_ssl_dendrite - avg_dice_orig_dendrite)
                / avg_dice_orig_dendrite
                * 100
            )
            if avg_dice_orig_dendrite > 0
            else float("inf")
        )

        spine_dice_improvement = (
            ((avg_dice_ssl_spine - avg_dice_orig_spine) / avg_dice_orig_spine * 100)
            if avg_dice_orig_spine > 0
            else float("inf")
        )

        dendrite_status = "提高" if dendrite_dice_improvement > 0 else "降低"
        spine_status = "提高" if spine_dice_improvement > 0 else "降低"

        print("\n===== 平均指标比较 (仅有标注图像) =====")
        print(
            f"半监督模型 - 树突: Dice={avg_dice_ssl_dendrite:.4f}, Jaccard={avg_jaccard_ssl_dendrite:.4f}, "
            f"Precision={avg_precision_ssl_dendrite:.4f}, Recall={avg_recall_ssl_dendrite:.4f}"
        )
        print(
            f"原始模型 - 树突: Dice={avg_dice_orig_dendrite:.4f}, Jaccard={avg_jaccard_orig_dendrite:.4f}, "
            f"Precision={avg_precision_orig_dendrite:.4f}, Recall={avg_recall_orig_dendrite:.4f}"
        )
        if avg_dice_orig_dendrite > 0:
            print(
                f"树突分割性能: 半监督模型比原始模型{dendrite_status}了 {abs(dendrite_dice_improvement):.2f}%"
            )
        else:
            print(
                f"树突分割性能: 半监督模型的Dice为{avg_dice_ssl_dendrite:.4f}，原始模型几乎没有效果"
            )

        print(
            f"半监督模型 - 棘突: Dice={avg_dice_ssl_spine:.4f}, Jaccard={avg_jaccard_ssl_spine:.4f}, "
            f"Precision={avg_precision_ssl_spine:.4f}, Recall={avg_recall_ssl_spine:.4f}"
        )
        print(
            f"原始模型 - 棘突: Dice={avg_dice_orig_spine:.4f}, Jaccard={avg_jaccard_orig_spine:.4f}, "
            f"Precision={avg_precision_orig_spine:.4f}, Recall={avg_recall_orig_spine:.4f}"
        )
        if avg_dice_orig_spine > 0:
            print(
                f"棘突分割性能: 半监督模型比原始模型{spine_status}了 {abs(spine_dice_improvement):.2f}%"
            )
        else:
            print(
                f"棘突分割性能: 半监督模型的Dice为{avg_dice_ssl_spine:.4f}，原始模型几乎没有效果"
            )

        # 按图像和模型组织结果
        results = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "comparison_summary": {
                "dendrite": {
                    "semi_supervised": {
                        "dice": float(avg_dice_ssl_dendrite),
                        "jaccard": float(avg_jaccard_ssl_dendrite),
                        "precision": float(avg_precision_ssl_dendrite),
                        "recall": float(avg_recall_ssl_dendrite),
                    },
                    "original": {
                        "dice": float(avg_dice_orig_dendrite),
                        "jaccard": float(avg_jaccard_orig_dendrite),
                        "precision": float(avg_precision_orig_dendrite),
                        "recall": float(avg_recall_orig_dendrite),
                    },
                    "improvement_percentage": (
                        float(dendrite_dice_improvement)
                        if not math.isinf(dendrite_dice_improvement)
                        else None
                    ),
                },
                "spine": {
                    "semi_supervised": {
                        "dice": float(avg_dice_ssl_spine),
                        "jaccard": float(avg_jaccard_ssl_spine),
                        "precision": float(avg_precision_ssl_spine),
                        "recall": float(avg_recall_ssl_spine),
                    },
                    "original": {
                        "dice": float(avg_dice_orig_spine),
                        "jaccard": float(avg_jaccard_orig_spine),
                        "precision": float(avg_precision_orig_spine),
                        "recall": float(avg_recall_orig_spine),
                    },
                    "improvement_percentage": (
                        float(spine_dice_improvement)
                        if not math.isinf(spine_dice_improvement)
                        else None
                    ),
                },
            },
            "per_image_metrics": {},
        }

        # 添加每个图像的详细指标
        for i, img_name in enumerate(image_names_with_gt):
            results["per_image_metrics"][img_name] = {
                "dendrite": {
                    "semi_supervised": ssl_metrics_dendrite[i],
                    "original": original_metrics_dendrite[i],
                    "improvement": ssl_metrics_dendrite[i]["dice"]
                    - original_metrics_dendrite[i]["dice"],
                },
                "spine": {
                    "semi_supervised": ssl_metrics_spine[i],
                    "original": original_metrics_spine[i],
                    "improvement": ssl_metrics_spine[i]["dice"]
                    - original_metrics_spine[i]["dice"],
                },
            }

        # 保存结果到JSON文件
        with open(os.path.join(args.output_path, "comparison_results.json"), "w") as f:
            json.dump(results, f, indent=2)

        # 保存结果到文本文件
        with open(os.path.join(args.output_path, "comparison_results.txt"), "w") as f:
            f.write("===== 模型性能比较报告 =====\n")
            f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"半监督模型: {args.model_path}\n")
            f.write(f"原始模型: {args.original_model_path}\n")
            f.write(f"测试图像目录: {args.test_path}\n")
            f.write(f"测试图像数量: {len(test_images)}\n")
            f.write(f"有标注的图像: {len(image_names_with_gt)}\n\n")

            f.write("===== 平均指标比较 =====\n")
            f.write(
                f"半监督模型 - 树突: Dice={avg_dice_ssl_dendrite:.4f}, Jaccard={avg_jaccard_ssl_dendrite:.4f}, "
                f"Precision={avg_precision_ssl_dendrite:.4f}, Recall={avg_recall_ssl_dendrite:.4f}\n"
            )
            f.write(
                f"原始模型 - 树突: Dice={avg_dice_orig_dendrite:.4f}, Jaccard={avg_jaccard_orig_dendrite:.4f}, "
                f"Precision={avg_precision_orig_dendrite:.4f}, Recall={avg_recall_orig_dendrite:.4f}\n"
            )
            if avg_dice_orig_dendrite > 0:
                f.write(
                    f"树突分割性能: 半监督模型比原始模型{dendrite_status}了 {abs(dendrite_dice_improvement):.2f}%\n\n"
                )
            else:
                f.write(
                    f"树突分割性能: 半监督模型的Dice为{avg_dice_ssl_dendrite:.4f}，原始模型几乎没有效果\n\n"
                )

            f.write(
                f"半监督模型 - 棘突: Dice={avg_dice_ssl_spine:.4f}, Jaccard={avg_jaccard_ssl_spine:.4f}, "
                f"Precision={avg_precision_ssl_spine:.4f}, Recall={avg_recall_ssl_spine:.4f}\n"
            )
            f.write(
                f"原始模型 - 棘突: Dice={avg_dice_orig_spine:.4f}, Jaccard={avg_jaccard_orig_spine:.4f}, "
                f"Precision={avg_precision_orig_spine:.4f}, Recall={avg_recall_orig_spine:.4f}\n"
            )
            if avg_dice_orig_spine > 0:
                f.write(
                    f"棘突分割性能: 半监督模型比原始模型{spine_status}了 {abs(spine_dice_improvement):.2f}%\n\n"
                )
            else:
                f.write(
                    f"棘突分割性能: 半监督模型的Dice为{avg_dice_ssl_spine:.4f}，原始模型几乎没有效果\n\n"
                )

            f.write("===== 单图像指标 =====\n")
            for i, img_name in enumerate(image_names_with_gt):
                f.write(f"\n图像 {img_name}:\n")

                ssl_dend_dice = ssl_metrics_dendrite[i]["dice"]
                orig_dend_dice = original_metrics_dendrite[i]["dice"]
                dend_diff = ssl_dend_dice - orig_dend_dice
                dend_status = "提高" if dend_diff > 0 else "降低"

                ssl_spine_dice = ssl_metrics_spine[i]["dice"]
                orig_spine_dice = original_metrics_spine[i]["dice"]
                spine_diff = ssl_spine_dice - orig_spine_dice
                spine_status = "提高" if spine_diff > 0 else "降低"

                f.write(
                    f"  树突 - 半监督: Dice={ssl_dend_dice:.4f}, 原始: Dice={orig_dend_dice:.4f}, "
                    f"差异: {dend_status}了 {abs(dend_diff)*100:.2f}%\n"
                )
                f.write(
                    f"  棘突 - 半监督: Dice={ssl_spine_dice:.4f}, 原始: Dice={orig_spine_dice:.4f}, "
                    f"差异: {spine_status}了 {abs(spine_diff)*100:.2f}%\n"
                )

        print(f"\n详细结果已保存到 {args.output_path} 目录")


if __name__ == "__main__":
    test_spines_comparison()
