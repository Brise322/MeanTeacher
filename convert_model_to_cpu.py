# convert_model_to_cpu.py
# 将MPS/CUDA模型权重转换为CPU兼容权重的工具

import os
import argparse
import torch
from networks.deepd3 import DeepD3


def convert_model_to_cpu(input_model_path, output_model_path=None):
    """
    将模型权重转换为CPU兼容格式，并保存

    Args:
        input_model_path: 输入模型路径
        output_model_path: 输出模型路径，如果不指定则自动生成

    Returns:
        output_model_path: 保存的CPU模型路径
    """
    if not os.path.exists(input_model_path):
        raise FileNotFoundError(f"找不到模型文件: {input_model_path}")

    print(f"正在加载模型: {input_model_path}")

    # 首先尝试直接加载到CPU
    try:
        # 强制加载到CPU
        model_state_dict = torch.load(
            input_model_path, map_location=torch.device("cpu")
        )

        # 如果加载的是state_dict而不是整个模型
        if isinstance(model_state_dict, dict) and "state_dict" in model_state_dict:
            model_state_dict = model_state_dict["state_dict"]

        # 创建模型并加载权重
        model = DeepD3(has_dropout=False)
        model.load_state_dict(model_state_dict)
        model = model.cpu()  # 确保模型在CPU上

        # 生成输出路径（如果未指定）
        if output_model_path is None:
            dir_name = os.path.dirname(input_model_path)
            base_name = os.path.basename(input_model_path)
            name_without_ext = os.path.splitext(base_name)[0]
            output_model_path = os.path.join(dir_name, f"{name_without_ext}_cpu.pth")

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_model_path), exist_ok=True)

        # 保存模型权重
        torch.save(model.state_dict(), output_model_path)
        print(f"模型已成功转换并保存到: {output_model_path}")

        return output_model_path

    except Exception as e:
        print(f"转换过程中出错: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="将MPS/CUDA模型权重转换为CPU兼容格式")
    parser.add_argument("--input", "-i", type=str, required=True, help="输入模型路径")
    parser.add_argument(
        "--output", "-o", type=str, default=None, help="输出模型路径（可选）"
    )

    # 添加各种常见模型路径作为默认选项
    model_choices = [
        "../model/DeepD3_UAMT_v2/best_model.pth",
        "../model/DeepD3_UAMT_3D/best_model.pth",
        "./model/DeepD3_UAMT_v2/final_model.pth",
        "./model/DeepD3_UAMT_3D/final_model.pth",
    ]
    parser.add_argument(
        "--model-list", action="store_true", help="显示所有可能的模型路径"
    )

    args = parser.parse_args()

    if args.model_list:
        print("常见模型路径:")
        for i, path in enumerate(model_choices, 1):
            print(f"{i}. {path}")
        return

    convert_model_to_cpu(args.input, args.output)


if __name__ == "__main__":
    main()
