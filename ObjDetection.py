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

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True) #MaskR-CNN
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

        mask = Image.open(mask_path) #実際に開く.

        mask = np.array(mask)

        obj_ids = np.unique(mask) #画像に含まれている値を全て取り出す.
        obj_ids = obj_ids[1:] #背景の色を除外.

        masks = mask == obj_ids[:, None, None] #画像から、それぞれの人の位置だけをTrueにして返す。複数の人を分離して保存する

        num_objs = len(obj_ids)
        boxes = []
        for i in range(num_objs):
            pos = np.where(masks[i]) #Trueの位置を返す.
            xmin = np.min(pos[1]) #[1]は列番号を格納している.
            xmax = np.max(pos[1])
            ymin = np.min(pos[0]) 
            ymax = np.max(pos[0])
            boxes.append([xmin, ymin, xmax, ymax])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)

        labels = torch.ones((num_objs,), dtype=torch.int64) #num_objは人の数を表す。人の数だけ1を生成.
        masks = torch.as_tensor(masks, dtype=torch.uint8)

        image_id = torch.tensor([index])
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) #人の高さ*幅

        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self): #クラスのオブジェクトにlenを適用した時は、画像の枚数を返す
        return len(self.imgs)

dataset = PennFundanDataset("PennFudanPed/")
dataset[0]

'''mask = Image.open("PennFudanPed/PedMasks/FudanPed00001_mask.png")

mask.putpalette([#ラベルごとに色を付けていく
    0, 0, 0,
    255, 0, 0,
    255, 255, 0,
    255, 153, 0
])
mask.show()'''