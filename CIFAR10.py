#CIFAR10を用いる.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor, Lambda
import matplotlib.pyplot as plt
import pandas as pd
from torchvision.io import read_image
import torch.onnx as onnx
import torchvision.models as models
import torch.nn.functional as F
import torch.optim as optim
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using {} device".format(device))

transform = transforms.Compose( #Sequentialに処理を行う.
    [ToTensor(), #PIL -> Tensor
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))] #画素値を正規化。RGBなので、三つ。平均値と標準偏差の二次元を記述している.
)

trainset = torchvision.datasets.CIFAR10(
    root="./data2",
    train=True,
    download=True,
    transform=transform
)

trainloader = torch.utils.data.DataLoader(
    trainset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

testset = torchvision.datasets.CIFAR10(
    root="./data2",
    train=False,
    download=True,
    transform=transform
)

testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 5)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

net = Net()
net.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)#運動量を有効化.

PATH = "./cifar_net.pth"

if os.path.exists(PATH):
    for epoch in range(2):
        running_loss = 0.0
        
        for i, data in enumerate(trainloader):
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()#パラメータの勾配を初期化.

            output = net(inputs)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()#更新.

            running_loss += loss.item()
            if i % 2000 == 1999:
                print(f"[{epoch + 1}, {i + 1}] loss: {running_loss / 2000}")
                running_loss = 0.0
    print("Finished training")
    torch.save(net.state_dict(), PATH)
'''else:
    print("loading save model")
    net.load_state_dict(torch.load(PATH))'''




'''def imshow(img):
    img = img / 2 + 0.5 #正規化を戻した
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

dataiter = iter(testloader)
images, labels = next(dataiter) #チュートリアルからの変更点

imshow(torchvision.utils.make_grid(images)) #make gridで複数画像を一枚に並べる。
print("".join("%5s" % classes[labels[j]] for j in range(4))) #"%5s"%"cat"は、catを5文字長で右寄せ表示

images.to(device)
labels.to(device)

net.load_state_dict(torch.load("cifar_net.pth"))
output = net(images)#バッチ4枚の出力結果が入る.

_, predicted = torch.max(output, 1)#それぞれの画像の分類.
print("Predicted: ", " ".join("%5s" % classes[predicted[j]] for j in range(4)), "\n")'''

correct = 0
total = 0
class_correct = list(0. for i in range(10))
class_total = list(0. for i in range(10))

with torch.no_grad():
    for data in testloader:
        images, labels = data
        images = images.to(device)
        labels = labels.to(device)
        outputs = net(images)

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0) #評価済みの画像の枚数.
        correct += (predicted == labels).sum().item()

        c = (predicted == labels)#[True True False True]などが返ってくる
        for i in range(4):
            label = labels[i]
            class_correct[label] += c[i].item()
            class_total[label] += 1


print(f"Accuracy of the network on the {total} test images: {100 * correct / total}")

for i in range(10):
    print(f"Accuracy of {classes[i]} : {100 * class_correct[i] / class_total[i]} %")

