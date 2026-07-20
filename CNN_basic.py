import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor, Lambda
import matplotlib.pyplot as plt
import pandas as pd
from torchvision.io import read_image
import torch.onnx as onnx
import torchvision.models as models
import torch.nn.functional as F
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using {} device".format(device))

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        #入力チャンネルは一つ、出力チャンネルは６つ、(3, 3)の畳み込み.
        self.conv1 = nn.Conv2d(1, 6, 3)
        self.conv2 = nn.Conv2d(6, 16, 3)

        self.fc1 = nn.Linear(16 * 6 * 6, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2)) #conv -> ReLU 0 -> pooling.
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, self.num_flat_features(x)) # ３次元出力を全結合層が入力できる一次元ベクトルに変形.
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def num_flat_features(self, x):
        size = x.size()[1:]#バッチの大きさ以外の大きさを取得
        num_features = 1
        for s in size:
            num_features *= s #畳みこんだ画像の大きさとチャネル数から、16 * 6 * 6を取り出した
        return num_features

net = Net()
print(net)

params = list(net.parameters())
print(len(params)) #５層かつ重みとバイアスの二つで、5*2 = 10.
print(params[0].size()) #[出力 入力　カーネル大　カーネル大]