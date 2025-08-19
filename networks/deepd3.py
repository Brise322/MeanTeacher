import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import tifffile as tiff
import numpy as np
import os
import gc
import cv2
import copy
from torchvision.transforms import v2
from torchvision.models import segmentation
from torchvision import tv_tensors



class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, activation, use_batchnorm=True):
        super(ConvLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.batchnorm = nn.BatchNorm2d(out_channels) if use_batchnorm else None
        self.activation = activation

    def forward(self, x, residual=None):
        x = self.conv(x)
        if self.batchnorm is not None:
            x = self.batchnorm(x)
        if residual is not None:#residual可能是外部输入，甚至不是本层的输入
            x += residual
        x = self.activation(x)
        return x
    
class Decoder(nn.Module):
    def __init__(self, filters, layers, activation):
        super(Decoder, self).__init__()
        self.layers = layers
        self.filters = filters
        self.activation = activation
        self.upsample = nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True)
        self.decoderlist = nn.ModuleList()
        for i in range(layers):
            self.decoderlist.append(ConvLayer(filters*3*2**(layers-1-i),filters*2**(layers-1-i),activation))#输入concat了多两倍channel
            self.decoderlist.append(ConvLayer(filters*2**(layers-1-i),filters*2**(layers-1-i),activation))
        self.final_conv = nn.Conv2d(self.filters, 1, kernel_size=1)
        
    def forward(self, x, from_encoder):
        for i in range(self.layers):
            x = self.upsample(x)
            x = torch.cat((x, from_encoder.pop()),dim=1)#cat in C channel for (N,C,H,W)
            x = self.decoderlist[2*i](x)
            x = self.decoderlist[2*i+1](x)

        x = self.final_conv(x)
        #最后一层激活函数sigmoid
        return x

class DeepD3(nn.Module):
    def __init__(self, filters=32, input_shape=(1, 128, 128), layers=4, activation=F.silu, has_dropout=False):
        #silu就是swish，tensorflow中的filter是卷积核个数即输出channel
        super(DeepD3, self).__init__()
        self.to_concat = []
        self.filters = filters
        self.layers = layers
        self.input_shape = input_shape
        self.activation = activation
        self.has_dropout = has_dropout

        self.encoder = nn.ModuleList()
        self.decoder_dendrites =Decoder(filters,layers,activation)
        self.decoder_spines = Decoder(filters,layers,activation)
        self.maxpool = nn.MaxPool2d(kernel_size=2)

        self.dropout = nn.Dropout2d(p=0.5, inplace=False)
        for i in range(layers):
            self.encoder.append(nn.Conv2d(1 if i == 0 else filters*2**(i-1),filters*2**i,kernel_size=1))
            self.encoder.append(ConvLayer(1 if i == 0 else filters*2**(i-1),filters*2**i,activation))
            self.encoder.append(ConvLayer(filters*2**i,filters*2**i,activation))
        self.latent = ConvLayer(filters*2**(layers-1),filters*2**layers,activation)
    def forward(self, x):

        #第二层开始
        for i in range(self.layers):
            residual = self.encoder[3*i](x)
            x = self.encoder[3*i+1](x)
            x = self.encoder[3*i+2](x,residual)
            self.to_concat.append(x)
            x = self.maxpool(x)
        #U的底部，latent层
        x = self.latent(x)
        if self.has_dropout:
            x=self.dropout(x)
        spines = self.decoder_spines(x,self.to_concat.copy())
        if self.has_dropout:
            spines=self.dropout(spines)
        spines = torch.sigmoid(spines)
        dendrites = self.decoder_dendrites(x,self.to_concat.copy())
        if self.has_dropout:
            dendrites=self.dropout(dendrites)
        dendrites = torch.sigmoid(dendrites)
        self.to_concat=[]
        return dendrites, spines 



