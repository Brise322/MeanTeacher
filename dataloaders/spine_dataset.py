import os
import torch
import numpy as np
from glob import glob
from torch.utils.data import Dataset
import tifffile as tiff
import itertools
from torch.utils.data.sampler import Sampler
from torchvision import tv_tensors

def spines_normalization(orig_image,image_range=[-1,1]):
    if orig_image.ndim == 4:
        normalized_image = np.zeros_like(orig_image).astype(np.float32)
        image = orig_image[:,0,...]
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
        # Shifting and scaling
        image = image * (image_range[1]-image_range[0]) + image_range[0]
        normalized_image[:,0,...] = image
        normalized_image[:,1,...] = orig_image[:,1,...]/orig_image[:,1,...].max()
        normalized_image[:,2,...] = orig_image[:,2,...]/orig_image[:,2,...].max()
    elif orig_image.ndim == 3:
        normalized_image = np.zeros_like(orig_image).astype(np.float32)
        image = orig_image
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
        # Shifting and scaling
        image = image * (image_range[1]-image_range[0]) + image_range[0]
        normalized_image = image 
    else:
        raise ValueError("Error: not a labeled or 3D-unlabeled image.")
        
        
    return normalized_image
class SpinesDataset_Labeled(Dataset):
    def __init__(self, folder_path, patch_size=(1, 128, 128), samples_per_epoch=50000, transform=None, min_content=None):
        """
        初始化TIFFDataset类。
        
        参数:
        folder_path (str): 包含TIFF图像的文件夹路径。
        patch_size (tuple): 每个patch的大小，形式为(Z, Y, X)。
        transform (callable, optional): 可选的transform函数，用于对数据进行预处理。
        """
        self.folder_path = folder_path
        self.patch_size = patch_size
        self.transform = transform
        self.samples_per_epoch = samples_per_epoch
        self.min_content = min_content
        self.patch_list = self._generate_patch_list()


    def _generate_patch_list(self):
        """
        生成patch列表。
        """
        patch_list = []
        image_list = []
        for filename in os.listdir(self.folder_path):
            if filename.endswith('.tif') or filename.endswith('.tiff'):
                file_path = os.path.join(self.folder_path, filename)
                raw_image = tiff.imread(file_path)
                
                # 确保图像有标注
                if raw_image.ndim != 4:
                    print(f"Skipping {filename}, not a labeled image.")
                    continue
                image_list.append(spines_normalization(raw_image)) 
            
        num_patch_generated = 0
        while(num_patch_generated < self.samples_per_epoch):
            #generate one patch
            image_num = np.random.choice(len(image_list))
            image = image_list[image_num]

            z, c, y, x = image.shape
            random_x = np.random.choice(x)
            random_y = np.random.choice(y)
            random_z = np.random.choice(z)
            if (random_x+self.patch_size[2])<x and (random_y+self.patch_size[1])<y and (random_z+self.patch_size[0])<z:
                #不出界

                patch = image[random_z:random_z+self.patch_size[0],
                            :, 
                            random_y:random_y+self.patch_size[1], 
                            random_x:random_x+self.patch_size[2]]
                count_dend = np.count_nonzero(patch[:,1,:,:])
                count_spine = np.count_nonzero(patch[:,2,:,:])

                if self.min_content is not None:
                    if count_dend > self.min_content or count_spine > self.min_content:
                        patch_list.append(patch)
                        num_patch_generated = num_patch_generated + 1
                else:
                    patch_list.append(patch)
                    num_patch_generated = num_patch_generated + 1

        return patch_list

    def __len__(self):
        """
        返回patch的总数。
        """
        return len(self.patch_list)

    def __getitem__(self, idx):
        """
        返回一个patch。
        """
        patch = self.patch_list[idx]
        """ 
        orig_image = patch[:,0,...]
        dendrite_mask = torch.from_numpy(patch[:,1,...]).float()
        spines_mask = torch.from_numpy(patch[:,2,...]).float() 
        """
        #归一到（-1,1）
        sample = {'image':tv_tensors.Image(patch[:,0,...], dtype=torch.float32),
                  'dendrite':tv_tensors.Mask(patch[:,1,...], dtype=torch.float32),
                  'spines':tv_tensors.Mask(patch[:,2,...], dtype=torch.float32),
                  }

        if self.transform:
            sample = self.transform(sample)
            
        return sample

class SpinesDataset_Unlabeled(Dataset):
    def __init__(self, folder_path, patch_size=(1, 128, 128), samples_per_epoch=200000, transform=None, min_content=None):
        """
        初始化TIFFDataset类。
        
        参数:
        folder_path (str): 包含TIFF图像的文件夹路径。
        patch_size (tuple): 每个patch的大小，形式为(Z, Y, X)。
        transform (callable, optional): 可选的transform函数，用于对数据进行预处理。
        """
        self.folder_path = folder_path
        self.patch_size = patch_size
        self.transform = transform
        self.samples_per_epoch = samples_per_epoch
        self.min_content = min_content
        self.patch_list = self._generate_patch_list()


    def _generate_patch_list(self):
        """
        生成patch列表。
        """
        patch_list = []
        image_list = []
        for filename in os.listdir(self.folder_path):
            if filename.endswith('.tif') or filename.endswith('.tiff'):
                file_path = os.path.join(self.folder_path, filename)
                raw_image = tiff.imread(file_path)
                
                # 标注图像提取第一channel，非标注图像整个送进去
                if raw_image.ndim == 4:
                    image_list.append(spines_normalization(raw_image[:,0,...]))
                elif raw_image.ndim == 3:
                    image_list.append(spines_normalization(raw_image)) 
                else:
                    print(f"Skipping {filename}, not a labeled or 3D-unlabeled image.")
                    continue
            
        num_patch_generated = 0
        while(num_patch_generated < self.samples_per_epoch):
            #generate one patch
            image_num = np.random.choice(len(image_list))
            image = image_list[image_num]

            z, y, x = image.shape
            random_x = np.random.choice(x)
            random_y = np.random.choice(y)
            random_z = np.random.choice(z)
            if (random_x+self.patch_size[2])<x and (random_y+self.patch_size[1])<y and (random_z+self.patch_size[0])<z:
                #不出界

                patch = image[random_z:random_z+self.patch_size[0],
                            random_y:random_y+self.patch_size[1], 
                            random_x:random_x+self.patch_size[2]]
                count_bright = np.count_nonzero(patch>0)

                if self.min_content is not None:
                    if count_bright > self.min_content :
                        patch_list.append(patch)
                        num_patch_generated = num_patch_generated + 1
                else:
                    patch_list.append(patch)
                    num_patch_generated = num_patch_generated + 1

        return patch_list

    def __len__(self):
        """
        返回patch的总数。
        """
        return len(self.patch_list)

    def __getitem__(self, idx):
        """
        返回一个patch。
        """
        patch = self.patch_list[idx]
        """ 
        orig_image = patch[:,0,...]
        dendrite_mask = torch.from_numpy(patch[:,1,...]).float()
        spines_mask = torch.from_numpy(patch[:,2,...]).float() 
        """
        #归一到（-1,1）
        sample = {'image':tv_tensors.Image(patch, dtype=torch.float32)}

        if self.transform:
            sample = self.transform(sample)
            
        return sample
