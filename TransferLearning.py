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
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using {} device".format(device))

data_transforms = { #dictionary
    "train": transforms.Compose([ #順番に適用.
        transforms.RandomResizedCrop(224), #data augmentation
        transforms.RandomHorizontalFlip(), #flipしてデータ量を増やす.
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    "val": transforms.Compose([
        transforms.Resize(256), #256より大きくても小さくても256にリサイズ
        transforms.CenterCrop(224), #中心224を切り取る
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

data_dir = "data3/hymenoptera_data"
image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),data_transforms[x]) for x in ["train", "val"]}
dataloaders  = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=0) for x in ["train",  "val"]}
dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "val"]}
class_names = image_datasets["train"].classes #クラス["ant", "bee"]を取得している.


def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict()) #モデルの重みを複製し、独立させた
    best_acc = 0.0

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch, num_epochs - 1))
        print("-" * 10)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()
            
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                #順伝播
                with torch.set_grad_enabled(phase == "train"): #phase == "train"のときのみ勾配計算ON.
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train": #更新
                        loss.backward()
                        optimizer.step()
                    
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            if phase == "train":
                scheduler.step() #学習率の更新.
            
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print("{} Loss: {:.4f} Acc: {:.4f}".format(
                phase, epoch_loss, epoch_acc
            ))

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
        print()
    time_elapses = time.time() - since
    print("Training complete in {:.0f}m {:.0f}".format(
        time_elapses // 60, time_elapses % 60
    ))
    print('Best val Acc: {:4f}'.format(best_acc))

    model.load_state_dict(best_model_wts)#一番良かったモデルに戻す
    return model

def visualize_model(model, num_images=6):
    was_training = model.training #training中は、model内部でmodel.trainingというフラグが立つ.
    model.eval()
    images_so_far = 0
    fig = plt.figure()

    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloaders["val"]):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(num_images // 2, 2, images_so_far)
                ax.axis("off")
                ax.set_title(f"predcted: {class_names[preds[j]]}")
                plt.imshow(inputs[j].cpu())

                if images_so_far == num_images:
                    model.train(mode=was_training)
                    return
        model.train(mode=was_training)


model_ft = models.resnet18(pretrained=True) #ResNetをロードする
num_ftrs = model_ft.fc.in_features #最後のfc（全結合層）の特徴量(ノード数512)を返す
model_ft = model_ft.to(device)

model_ft.fc = nn.Linear(num_ftrs, 2) #出力は2
model_ft = model_ft.to(device)
criterion = nn.CrossEntropyLoss()
optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)

exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1) #７エポックごとに学習率を1/10

model_ft = train_model(model_ft, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=25)




'''def imshow(inp, title=None):
    inp = inp.numpy().transpose((1, 2, 0)) #numpy配列の中身を並び替えている
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean #正規化を元に戻す
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)

inputs, classes = next(iter(dataloaders["train"]))

out = torchvision.utils.make_grid(inputs) #複数枚の画像を並べて表示

imshow(out, title=[class_names[x] for x in classes])
plt.show()'''