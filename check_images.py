#!/usr/bin/env python3
# check_images.py
# 检查TIFF图像的格式和维度
import os
import sys
import tifffile as tiff
import numpy as np


def inspect_tiff_files(directory):
    """检查目录中所有TIFF文件的格式和维度"""
    print(f"\n检查目录: {directory}")

    if not os.path.exists(directory):
        print(f"  错误: 目录不存在!")
        return

    tiff_files = [f for f in os.listdir(directory) if f.endswith((".tif", ".tiff"))]

    if not tiff_files:
        print(f"  没有找到TIFF文件")
        return

    print(f"  找到 {len(tiff_files)} 个TIFF文件")

    for filename in tiff_files:
        file_path = os.path.join(directory, filename)
        try:
            img = tiff.imread(file_path)
            print(f"\n  文件: {filename}")
            print(f"  维度: {img.ndim}")
            print(f"  形状: {img.shape}")
            print(f"  数据类型: {img.dtype}")
            print(f"  值范围: {img.min()} 到 {img.max()}")

            # 如果是3D或4D图像，检查几个切片
            if img.ndim >= 3:
                print(f"  第一个切片:")
                first_slice = img[0]
                print(f"    形状: {first_slice.shape}")
                print(f"    值范围: {first_slice.min()} 到 {first_slice.max()}")

                if img.ndim == 4:  # 如果是4D，打印第一个切片的通道信息
                    for c in range(min(3, first_slice.shape[0])):
                        channel = first_slice[c]
                        print(
                            f"    通道 {c} 值范围: {channel.min()} 到 {channel.max()}"
                        )
                        print(f"    通道 {c} 非零像素: {np.count_nonzero(channel)}")

        except Exception as e:
            print(f"  读取文件 {filename} 时出错: {e}")
            continue


if __name__ == "__main__":
    # 检查标记和未标记图像目录
    labeled_dir = "./data/labeled_images"
    unlabeled_dir = "./data/unlabeled_images"

    inspect_tiff_files(labeled_dir)
    inspect_tiff_files(unlabeled_dir)

    print("\n检查完成！")
