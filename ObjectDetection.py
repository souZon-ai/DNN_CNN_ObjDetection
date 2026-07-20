import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms, models
from torchvision.transforms import ToTensor, Lambda
import matplotlib.pyplot as plt
import time
import copy
import pandas as pd
from torchvision.io import read_image
import torch.onnx as onnx
import torchvision.models as models
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PIL import Image
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using {} device".format(device))

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
num_classes = 2 #人と背景の2
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

class PennFundanDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root #親クラスに保存.
        self.transforms = transforms #画像変換を保存.

        self.imgs = list(sorted(os.listdir(os.path.join(root, "PNGImages"))))#画像の名前をリスト化してソート.
        self.masks = list(sorted(os.listdir(os.path.join(root, "PedMasks"))))
    
    def __getitem__(self, index):
        img_path = os.path.join(self.root, "PNGImages", self.imgs[index])#画像までのパスを作る
        mask_path = os.path.join(self.root, "PedMasks", self.masks[index])
        return super().__getitem__(index)

'''mask = Image.open("PennFudanPed/PedMasks/FudanPed00001_mask.png")

mask.putpalette([#ラベルごとに色を付けていく
    0, 0, 0,
    255, 0, 0,
    255, 255, 0,
    255, 153, 0
])
mask.show()'''