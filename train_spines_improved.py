# train_spines_improved.py
import os
import sys
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import shutil
import argparse
import logging
import time
import random
import numpy as np

import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torchvision.utils import make_grid
from datetime import datetime
from networks.deepd3 import DeepD3
from utils import ramps, losses
from dataloaders.spine_dataset import SpinesDataset_Labeled, SpinesDataset_Unlabeled

from torch.utils.data import DataLoader
import os
from torchvision.transforms import v2


parser = argparse.ArgumentParser()
parser.add_argument(
    "--labeled_dir",
    type=str,
    default="./data/labeled_images",
    help="有标签图像目录路径",
)
parser.add_argument(
    "--unlabeled_dir",
    type=str,
    default="./data/unlabeled_images",
    help="无标签图像目录路径",
)
parser.add_argument("--exp", type=str, default="DeepD3_UAMT_v2", help="实验名称")
parser.add_argument("--max_iterations", type=int, default=6000, help="最大训练迭代次数")
parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
parser.add_argument("--labeled_bs", type=int, default=2, help="有标签样本批次大小")
parser.add_argument("--base_lr", type=float, default=0.0005, help="基础学习率")
parser.add_argument("--deterministic", type=int, default=1, help="是否使用确定性训练")
parser.add_argument("--seed", type=int, default=1337, help="随机种子")
parser.add_argument(
    "--gpu", type=str, default="0", help='GPU ID，使用"cpu"为CPU，"mps"为Apple Silicon'
)
parser.add_argument("--ema_decay", type=float, default=0.99, help="指数移动平均衰减率")
parser.add_argument(
    "--consistency_type", type=str, default="mse", help="一致性损失类型"
)
parser.add_argument("--consistency", type=float, default=1.0, help="一致性权重")
parser.add_argument(
    "--consistency_rampup", type=float, default=40.0, help="一致性权重预热轮数"
)
parser.add_argument("--samples_per_epoch", type=int, default=250, help="每轮训练样本数")
args = parser.parse_args()

# 简单的数据增强
image_transforms = v2.Compose(
    [
        v2.RandomAutocontrast(p=0.25),
        v2.RandomApply(
            transforms=[
                v2.RandomRotation(
                    degrees=10, interpolation=v2.InterpolationMode.BILINEAR
                )
            ],
            p=0.5,
        ),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.25),
        v2.RandomApply(transforms=[v2.GaussianBlur(kernel_size=3)], p=0.25),
    ]
)

# 模型保存路径
snapshot_path = f"../model/{args.exp}/"

# 设置设备
device = torch.device("cpu")
if args.gpu == "mps" and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("使用 Apple MPS 加速")
elif args.gpu != "cpu" and torch.cuda.is_available():
    device = torch.device("cuda")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print("使用 CUDA 加速，设备:", args.gpu)
else:
    print("使用 CPU 运行")

batch_size = args.batch_size
max_iterations = args.max_iterations
base_lr = args.base_lr
labeled_bs = args.labeled_bs

# 设置随机种子以保证可重复性
if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
    elif device.type == "mps":
        pass

patch_size = (1, 128, 128)


def get_current_consistency_weight(epoch):
    """根据当前训练轮数计算一致性权重"""
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    """更新EMA模型参数"""
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)


def check_datasets():
    """检查数据集目录是否存在、是否有足够的图像文件"""
    data_dirs = [args.labeled_dir, args.unlabeled_dir]
    for d in data_dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"创建目录: {d}")
            print(f"警告: {d} 目录不存在，已创建。请确保在训练前放入图像文件！")
            return False

        # 检查目录中的图像文件数量
        image_count = len([f for f in os.listdir(d) if f.endswith((".tif", ".tiff"))])
        if image_count == 0:
            print(f"错误: {d} 目录中没有找到图像文件(.tif/.tiff)！")
            return False
        print(f"找到 {image_count} 个图像文件在 {d}")

    return True


if __name__ == "__main__":
    # 检查数据集
    if not check_datasets():
        print("数据集检查失败，请确保数据准备正确后再运行训练脚本。")
        sys.exit(1)

    # 创建模型保存目录
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + "/code"):
        shutil.rmtree(snapshot_path + "/code")
    shutil.copytree(
        ".", snapshot_path + "/code", shutil.ignore_patterns([".git", "__pycache__"])
    )

    # 设置日志
    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # 创建模型函数
    def create_model(ema=False):
        net = DeepD3(has_dropout=True)
        model = net.to(device)
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    # 创建模型和EMA模型
    model = create_model()
    ema_model = create_model(ema=True)

    # 加载数据集
    try:
        labeled_dataset = SpinesDataset_Labeled(
            folder_path=args.labeled_dir,
            transform=image_transforms,
            min_content=10,
            samples_per_epoch=args.samples_per_epoch,
        )

        unlabeled_dataset = SpinesDataset_Unlabeled(
            folder_path=args.unlabeled_dir,
            transform=image_transforms,
            min_content=10,
            samples_per_epoch=args.samples_per_epoch,
        )

        print(
            f"成功加载数据集 - 标注样本: {len(labeled_dataset)}个, 未标注样本: {len(unlabeled_dataset)}个"
        )

        labeled_trainloader = DataLoader(
            labeled_dataset, batch_size=labeled_bs, shuffle=True, drop_last=True
        )
        unlabeled_trainloader = DataLoader(
            unlabeled_dataset,
            batch_size=batch_size - labeled_bs,
            shuffle=True,
            drop_last=True,
        )

        print(
            f"每个批次包含 {labeled_bs} 个标注样本和 {batch_size-labeled_bs} 个未标注样本"
        )
    except Exception as e:
        print(f"加载数据集出错: {e}")
        print(
            f"请确认 {args.labeled_dir} 和 {args.unlabeled_dir} 目录下有正确的图像文件"
        )
        sys.exit(1)

    # 设置模型为训练模式
    model.train()
    ema_model.train()

    # 优化器和学习率调度器
    optimizer = optim.Adam(model.parameters(), lr=base_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    # TensorBoard记录器
    TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
    writer = SummaryWriter(snapshot_path + "/log/" + TIMESTAMP)
    logging.info(f"每轮约 {len(labeled_trainloader)} 个批次")

    iter_num = 0
    max_epoch = (
        (max_iterations // len(labeled_trainloader)) + 1
        if len(labeled_trainloader) > 0
        else 20
    )
    lr_ = base_lr
    best_loss = float("inf")

    try:
        # 定义进度条
        progress_bar = tqdm(total=max_iterations, desc="训练进度", ncols=100)

        for epoch_num in range(max_epoch):
            epoch_loss = 0
            epoch_samples = 0

            print(
                f"\n开始第 {epoch_num+1}/{max_epoch} 轮训练 ({datetime.now().strftime('%H:%M:%S')})"
            )

            for i_batch, batch in enumerate(
                zip(labeled_trainloader, unlabeled_trainloader)
            ):
                time1 = time.time()

                [labeled_batch, unlabeled_batch] = batch

                image_batch = labeled_batch["image"].to(device)
                dendrites_batch = labeled_batch["dendrite"].to(device)
                spines_batch = labeled_batch["spines"].to(device)

                unlabeled_image_batch = unlabeled_batch["image"].to(device)

                # 为unlabeled_image_batch添加噪声
                noise = torch.clamp(
                    torch.randn_like(unlabeled_image_batch) * 0.1, -0.2, 0.2
                )
                ema_inputs = unlabeled_image_batch + noise

                # 前向传播 - 标记数据
                dendrites_out_labeled, spines_out_labeled = model(image_batch)

                # 前向传播 - 未标记数据
                dendrites_out_unlabeled, spines_out_unlabeled = model(
                    unlabeled_image_batch
                )

                # EMA模型前向传播
                with torch.no_grad():
                    dendrites_ema_out, spines_ema_out = ema_model(ema_inputs)

                # 计算监督损失
                labeled_mse_loss = F.mse_loss(
                    spines_out_labeled, spines_batch
                ) + F.mse_loss(dendrites_out_labeled, dendrites_batch)

                dice_loss_dendrite = losses.dice_loss(
                    dendrites_out_labeled, dendrites_batch
                )
                dice_loss_spine = losses.dice_loss(spines_out_labeled, spines_batch)

                supervised_loss = (
                    labeled_mse_loss + dice_loss_dendrite + dice_loss_spine
                )

                # 计算一致性损失
                consistency_weight = get_current_consistency_weight(epoch_num)

                # 直接计算未标记数据与其EMA预测之间的MSE损失
                consistency_loss_dendrite = F.mse_loss(
                    dendrites_out_unlabeled, dendrites_ema_out
                )
                consistency_loss_spine = F.mse_loss(
                    spines_out_unlabeled, spines_ema_out
                )
                consistency_loss = consistency_weight * (
                    consistency_loss_dendrite + consistency_loss_spine
                )

                # 总损失
                loss = supervised_loss + consistency_loss

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # 更新EMA模型
                update_ema_variables(model, ema_model, args.ema_decay, iter_num)

                iter_num += 1
                epoch_loss += loss.item()
                epoch_samples += 1

                # 更新进度条
                progress_bar.update(1)
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "sup_loss": f"{supervised_loss.item():.4f}",
                        "cons_loss": f"{consistency_loss.item():.4f}",
                        "lr": f"{lr_:.6f}",
                    }
                )

                # 记录指标到TensorBoard
                writer.add_scalar("lr", lr_, iter_num)
                writer.add_scalar("loss/total_loss", loss.item(), iter_num)
                writer.add_scalar(
                    "loss/supervised_loss", supervised_loss.item(), iter_num
                )
                writer.add_scalar(
                    "loss/consistency_loss", consistency_loss.item(), iter_num
                )
                writer.add_scalar(
                    "loss/consistency_weight", consistency_weight, iter_num
                )
                writer.add_scalar("loss/mse_loss", labeled_mse_loss.item(), iter_num)
                writer.add_scalar(
                    "loss/dice_loss_dendrite", dice_loss_dendrite.item(), iter_num
                )
                writer.add_scalar(
                    "loss/dice_loss_spine", dice_loss_spine.item(), iter_num
                )
                writer.add_scalar(
                    "loss/consistency_loss_dendrite",
                    consistency_loss_dendrite.item(),
                    iter_num,
                )
                writer.add_scalar(
                    "loss/consistency_loss_spine",
                    consistency_loss_spine.item(),
                    iter_num,
                )

                # 每50个批次打印详细信息
                if iter_num % 50 == 0:
                    logging.info(
                        f"迭代 {iter_num}/{max_iterations} | 总损失: {loss.item():.4f} | "
                        f"监督损失: {supervised_loss.item():.4f} | 一致性损失: {consistency_loss.item():.4f} | "
                        f"一致性权重: {consistency_weight:.4f} | 学习率: {lr_:.6f}"
                    )

                # 每500个迭代保存一次模型
                if iter_num % 500 == 0:
                    save_mode_path = os.path.join(snapshot_path, f"iter_{iter_num}.pth")
                    torch.save(model.state_dict(), save_mode_path)
                    logging.info(f"保存检查点到 {save_mode_path}")

                if iter_num >= max_iterations:
                    break

            # 每个epoch结束后更新学习率
            epoch_loss = (
                epoch_loss / epoch_samples if epoch_samples > 0 else float("inf")
            )
            scheduler.step(epoch_loss)
            lr_ = optimizer.param_groups[0]["lr"]

            # 保存当前最佳模型
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                save_mode_path = os.path.join(snapshot_path, "best_model.pth")
                torch.save(model.state_dict(), save_mode_path)
                logging.info(f"保存最佳模型到 {save_mode_path}, 损失: {best_loss:.4f}")

            logging.info(
                f"第 {epoch_num+1} 轮训练完成, 平均损失: {epoch_loss:.4f}, 学习率更新为: {lr_:.6f}"
            )

            if iter_num >= max_iterations:
                break

        # 保存最终模型
        save_mode_path = os.path.join(snapshot_path, "final_model.pth")
        torch.save(model.state_dict(), save_mode_path)
        logging.info(f"训练完成！保存最终模型到 {save_mode_path}")
        progress_bar.close()

    except KeyboardInterrupt:
        logging.info("训练被用户中断！")
        # 保存中断时的模型
        save_mode_path = os.path.join(snapshot_path, f"interrupted_iter_{iter_num}.pth")
        torch.save(model.state_dict(), save_mode_path)
        logging.info(f"保存中断点检查点到 {save_mode_path}")

    except Exception as e:
        logging.error(f"训练过程中出错: {e}")
        import traceback

        traceback.print_exc()

    finally:
        writer.close()
        logging.info("训练资源清理完成")
