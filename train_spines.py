# train_spines.py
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
from torch.utils.data import Dataset, DataLoader
import os
import cv2
from torchvision.transforms import v2
import tifffile as tiff
from torchvision import tv_tensors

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
parser.add_argument("--exp", type=str, default="DeepD3_UAMT_3D", help="实验名称")
parser.add_argument(
    "--max_iterations", type=int, default=10000, help="最大训练迭代次数"
)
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
parser.add_argument("--consistency", type=float, default=2.0, help="一致性权重")
parser.add_argument(
    "--consistency_rampup", type=float, default=40.0, help="一致性权重预热轮数"
)
parser.add_argument(
    "--dendrite_weight", type=float, default=2.0, help="树突分割损失权重"
)
parser.add_argument("--samples_per_epoch", type=int, default=250, help="每轮训练样本数")
args = parser.parse_args()

# 图像增强策略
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
dendrite_weight = args.dendrite_weight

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


def normalize_image(image, range_min=-1, range_max=1):
    """规范化图像到指定范围"""
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    # 避免除零错误
    img_min = image.min()
    img_max = image.max()
    
    if img_max - img_min < 1e-6:
        return np.zeros_like(image, dtype=np.float32)
    
    # 归一化到 [0, 1]
    normalized = (image - img_min) / (img_max - img_min)
    
    # 缩放到目标范围
    normalized = normalized * (range_max - range_min) + range_min
    return normalized


class LabeledSpinesDataset(Dataset):
    """标记神经元数据集 - 处理4D图像 (Z,C,H,W)"""

    def __init__(
        self,
        folder_path,
        patch_size=(128, 128),
        samples_per_epoch=250,
        transform=None,
        min_content=10,
    ):
        self.folder_path = folder_path
        self.patch_size = patch_size
        self.transform = transform
        self.samples_per_epoch = samples_per_epoch
        self.min_content = min_content

        # 存储处理后的图像和标签
        self.images = []
        self.dendrites = []
        self.spines = []

        self._load_images()
        print(f"成功加载 {len(self.images)} 个标记图像样本")

        # 如果样本数少于需求，进行复制
        if len(self.images) < samples_per_epoch:
            multiplier = int(np.ceil(samples_per_epoch / len(self.images)))
            self.images = self.images * multiplier
            self.dendrites = self.dendrites * multiplier
            self.spines = self.spines * multiplier

        # 随机采样到指定数量
        if len(self.images) > samples_per_epoch:
            indices = np.random.choice(len(self.images), samples_per_epoch, replace=False)
            self.images = [self.images[i] for i in indices]
            self.dendrites = [self.dendrites[i] for i in indices]
            self.spines = [self.spines[i] for i in indices]

        print(f"最终使用 {len(self.images)} 个样本训练")

    def _load_images(self):
        """加载所有TIFF图像并处理"""
        tiff_files = [f for f in os.listdir(self.folder_path) if f.endswith((".tif", ".tiff"))]

        if not tiff_files:
            raise ValueError(f"在 {self.folder_path} 中找不到TIFF图像文件")

        print(f"在 {self.folder_path} 中找到 {len(tiff_files)} 个TIFF文件")

        for filename in tiff_files:
            try:
                file_path = os.path.join(self.folder_path, filename)
                raw_image = tiff.imread(file_path)

                # 处理4D图像 (Z,C,H,W)
                if raw_image.ndim == 4 and raw_image.shape[1] >= 3:
                    for z in range(raw_image.shape[0]):
                        # 提取图像和标签
                        img = raw_image[z, 0].copy()  # 图像 (第一个通道)
                        dendrite = raw_image[z, 1].copy()  # 树突标签 (第二个通道)
                        spine = raw_image[z, 2].copy()  # 棘突标签 (第三个通道)

                        # 检查是否有标签
                        if np.count_nonzero(dendrite) > self.min_content or np.count_nonzero(spine) > self.min_content:
                            # 调整大小到目标尺寸
                            img_resized = cv2.resize(img, self.patch_size)
                            dendrite_resized = cv2.resize(dendrite, self.patch_size)
                            spine_resized = cv2.resize(spine, self.patch_size)

                            # 这里实现了切块训练的思想：
                            # 1. 我们将不同尺寸的图像统一调整为固定大小的patch(补丁/切块)
                            # 2. 这样做可以让批次训练更加高效(所有样本尺寸一致)
                            # 3. 小尺寸的patch也可以减少内存占用，允许使用更大的批次大小
                            # 4. 通过从不同位置采样多个patch，可以增加训练样本的多样性
                            
                            # 归一化
                            img_norm = normalize_image(img_resized)
                            dendrite_norm = (dendrite_resized > 0).astype(np.float32)
                            spine_norm = (spine_resized > 0).astype(np.float32)

                            self.images.append(img_norm)
                            self.dendrites.append(dendrite_norm)
                            self.spines.append(spine_norm)

                # 处理3D图像 (C,H,W)
                elif raw_image.ndim == 3 and raw_image.shape[0] == 3:
                    img = raw_image[0].copy()  # 图像
                    dendrite = raw_image[1].copy()  # 树突标签
                    spine = raw_image[2].copy()  # 棘突标签

                    # 检查是否有标签
                    if np.count_nonzero(dendrite) > self.min_content or np.count_nonzero(spine) > self.min_content:
                        # 调整大小到目标尺寸
                        img_resized = cv2.resize(img, self.patch_size)
                        dendrite_resized = cv2.resize(dendrite, self.patch_size)
                        spine_resized = cv2.resize(spine, self.patch_size)

                        # 归一化
                        img_norm = normalize_image(img_resized)
                        dendrite_norm = (dendrite_resized > 0).astype(np.float32)
                        spine_norm = (spine_resized > 0).astype(np.float32)

                        self.images.append(img_norm)
                        self.dendrites.append(dendrite_norm)
                        self.spines.append(spine_norm)

                else:
                    print(f"跳过 {filename}，不支持的图像格式，维度: {raw_image.ndim}, 形状: {raw_image.shape}")

            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                import traceback
                traceback.print_exc()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 获取处理好的图像和标签
        image = self.images[idx]
        dendrite = self.dendrites[idx]
        spine = self.spines[idx]

        # 创建样本
        sample = {
            "image": tv_tensors.Image(torch.from_numpy(image).unsqueeze(0), dtype=torch.float32),
            "dendrite": tv_tensors.Mask(torch.from_numpy(dendrite), dtype=torch.float32),
            "spines": tv_tensors.Mask(torch.from_numpy(spine), dtype=torch.float32),
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


class UnlabeledSpinesDataset(Dataset):
    """无标记神经元数据集 - 处理3D图像 (Z,H,W)"""

    def __init__(
        self,
        folder_path,
        patch_size=(128, 128),
        samples_per_epoch=250,
        transform=None,
        min_content=10,
    ):
        self.folder_path = folder_path
        self.patch_size = patch_size
        self.transform = transform
        self.samples_per_epoch = samples_per_epoch
        self.min_content = min_content
        
        # 存储处理后的图像
        self.images = []
        
        self._load_images()
        print(f"成功加载 {len(self.images)} 个无标记图像样本")
        
        # 如果样本数少于需求，进行复制
        if len(self.images) < samples_per_epoch:
            multiplier = int(np.ceil(samples_per_epoch / len(self.images)))
            self.images = self.images * multiplier
        
        # 随机采样到指定数量
        if len(self.images) > samples_per_epoch:
            indices = np.random.choice(len(self.images), samples_per_epoch, replace=False)
            self.images = [self.images[i] for i in indices]
        
        print(f"最终使用 {len(self.images)} 个无标记样本训练")

    def _load_images(self):
        """加载所有TIFF图像并处理"""
        tiff_files = [f for f in os.listdir(self.folder_path) if f.endswith((".tif", ".tiff"))]
        
        if not tiff_files:
            raise ValueError(f"在 {self.folder_path} 中找不到TIFF图像文件")
        
        print(f"在 {self.folder_path} 中找到 {len(tiff_files)} 个TIFF文件")
        
        for filename in tiff_files:
            try:
                file_path = os.path.join(self.folder_path, filename)
                raw_image = tiff.imread(file_path)
                
                # 处理3D图像 (Z,H,W) - 无标签图像的格式
                if raw_image.ndim == 3:
                    for z in range(raw_image.shape[0]):
                        # 提取单个切片
                        img = raw_image[z].copy()
                        
                        # 检查是否有足够的内容
                        if np.count_nonzero(img) > self.min_content:
                            # 调整大小到目标尺寸
                            img_resized = cv2.resize(img, self.patch_size)
                            
                            # 归一化
                            img_norm = normalize_image(img_resized)
                            
                            self.images.append(img_norm)
                
                else:
                    print(f"跳过 {filename}，不支持的图像格式，维度: {raw_image.ndim}")
            
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {e}")
                import traceback
                traceback.print_exc()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 获取处理好的图像
        image = self.images[idx]
        
        # 创建样本
        sample = {
            "image": tv_tensors.Image(torch.from_numpy(image).unsqueeze(0), dtype=torch.float32)
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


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
        labeled_dataset = LabeledSpinesDataset(
            folder_path=args.labeled_dir,
            transform=image_transforms,
            min_content=10,
            samples_per_epoch=args.samples_per_epoch,
        )

        unlabeled_dataset = UnlabeledSpinesDataset(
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
        import traceback

        traceback.print_exc()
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

                # 调整标记数据的输出维度 - 只做一次
                dendrites_out_labeled = dendrites_out_labeled.squeeze(1) 
                spines_out_labeled = spines_out_labeled.squeeze(1)  

                # 前向传播 - 未标记数据
                dendrites_out_unlabeled, spines_out_unlabeled = model(unlabeled_image_batch)

                # EMA模型前向传播
                with torch.no_grad():
                    dendrites_ema_out, spines_ema_out = ema_model(ema_inputs)

                # 调整未标记数据的输出维度
                dendrites_out_unlabeled = dendrites_out_unlabeled.squeeze(1)
                spines_out_unlabeled = spines_out_unlabeled.squeeze(1)
                dendrites_ema_out = dendrites_ema_out.squeeze(1)
                spines_ema_out = spines_ema_out.squeeze(1)

                # 计算监督损失 - 增加树突权重
                labeled_mse_loss = F.mse_loss(
                    spines_out_labeled, spines_batch
                ) + dendrite_weight * F.mse_loss(dendrites_out_labeled, dendrites_batch)

                dice_loss_dendrite = losses.dice_loss(
                    dendrites_out_labeled, dendrites_batch
                )
                dice_loss_spine = losses.dice_loss(spines_out_labeled, spines_batch)

                # 增加树突权重
                supervised_loss = (
                    labeled_mse_loss
                    + dendrite_weight * dice_loss_dendrite
                    + dice_loss_spine
                )

                # 计算一致性损失
                consistency_weight = get_current_consistency_weight(epoch_num)

                # 计算未标记数据与其EMA预测之间的MSE损失 (只计算一次)
                consistency_loss_dendrite = F.mse_loss(
                    dendrites_out_unlabeled, dendrites_ema_out
                )
                consistency_loss_spine = F.mse_loss(
                    spines_out_unlabeled, spines_ema_out
                )

                # 增加树突权重
                consistency_loss = consistency_weight * (
                    dendrite_weight * consistency_loss_dendrite + consistency_loss_spine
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

                # 增加树突权重
                consistency_loss = consistency_weight * (
                    dendrite_weight * consistency_loss_dendrite + consistency_loss_spine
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
                writer.add_scalar(
                    "loss/labeled_mse_loss", labeled_mse_loss.item(), iter_num
                )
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
