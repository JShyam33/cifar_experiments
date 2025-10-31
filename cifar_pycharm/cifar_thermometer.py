import math

import torch

import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torch.nn as nn
import cv2
from copy import deepcopy
import numpy as np
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from torch.nn.modules.upsampling import Upsample
import scipy.fft
import pywt
import  torch_dwn as dwn


# Check if GPU is available, and if not, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ThermometerEncoder:
    def __init__(self,size):
        self.size = size

    def __call__(self, img_orig, *args, **kwargs):
        # Convert input tensor to NumPy array and reshape to (C, H, W)
        img_np = img_orig.numpy().reshape(3, self.size,self.size)


        therm = dwn.Thermometer(10).fit(img_np)
        out_tensor = therm.binarize(img_np).flatten(start_dim=0)

        return  out_tensor

transforms_cifar_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((32,32)),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(degrees=10),
        #transforms.RandomCrop(64)
    ], p=0.3),
    ThermometerEncoder(32),

])

transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((32,32)),
    ThermometerEncoder(32),
])

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root='./ndata', train=True, download=True, transform=transforms_cifar_train)
test_dataset = datasets.CIFAR10(root='./ndata', train=False, download=True, transform=transforms_cifar)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()

        self.block_start = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 3 * 10, 2584),
            nn.BatchNorm1d(2584),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.block_feat_1 = nn.Sequential(nn.Linear(2584, 1597), nn.BatchNorm1d(1597), nn.ReLU())
        self.block_feat_2 = nn.Sequential(nn.Linear(1597, 987), nn.BatchNorm1d(987), nn.ReLU())
        self.block_feat_3 = nn.Sequential(nn.Linear(987, 610), nn.BatchNorm1d(610), nn.ReLU())
        self.block_feat_4 = nn.Sequential(nn.Linear(610, 377), nn.BatchNorm1d(377), nn.ReLU())

        self.block_feat_5 = nn.Sequential(nn.Linear(377, 610), nn.BatchNorm1d(610), nn.ReLU())
        self.block_feat_6 = nn.Sequential(nn.Linear(610, 987), nn.BatchNorm1d(987), nn.ReLU())
        self.block_feat_7 = nn.Sequential(nn.Linear(987, 1597), nn.BatchNorm1d(1597), nn.ReLU())
        self.block_feat_8 = nn.Sequential(nn.Linear(1597, 2584), nn.BatchNorm1d(2584), nn.ReLU())



        self.block_end = nn.Sequential(
            nn.Linear(2584, 4181),
            nn.BatchNorm1d(4181),
            nn.ReLU(),

            nn.Dropout(0.3),
            nn.Linear(4181, num_classes),
        )

        self.dropout_25 = nn.Dropout(0.25)
        self.dropout_15 = nn.Dropout(0.15)
        self.dropout_3 = nn.Dropout(0.3)
        self.thermometer = ThermometerEncoder(32)



        self.init_coeff = 1
        self._initialize_weights()



    def forward(self, x2):
        batch_size = x2.shape[0]

        x2 = self.block_start(x2)
        feat_1 = self.block_feat_1(x2)
        feat_1 = self.dropout_15(feat_1)
        feat_2 = self.block_feat_2(feat_1)
        feat_2 = self.dropout_25(feat_2)
        feat_3 = self.block_feat_3(feat_2)
        feat_3 = self.dropout_3(feat_3)
        feat_4 = self.block_feat_4(feat_3)

        feat_5 = self.block_feat_5(feat_4) + feat_3
        feat_5 = self.dropout_3(feat_5)
        feat_6 = self.block_feat_6(feat_5) + feat_2
        feat_6 = self.dropout_25(feat_6)
        feat_7 = self.block_feat_7(feat_6) + feat_1
        feat_7 = self.dropout_15(feat_7)
        feat_8 = self.block_feat_8(feat_7)

        ox1 = self.block_end(feat_8)


        return feat_1,ox1

    def _initialize_weights(self):
        # Initialize convolutional and linear layers using Xavier initialization.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)




def train(model, train_loader, epochs, learning_rate, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            
            student_features, outputs = model(inputs)

            # Calculate loss without applying criterion
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader)}")


def test(model, test_loader, device):
    model.to(device)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            features, outputs = model(inputs)
            _, predicted = torch.max(outputs, dim=1)  # Get class predictions

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy


nn_light = LightNN(num_classes=10).to(device)

train(nn_light, train_loader, 100, 0.003, device)
test_accuracy_light_ce_and_kd = test(nn_light, test_loader, device)

print("Test accuracy : " + str(test_accuracy_light_ce_and_kd))

# Save the model
torch.save(nn_light.state_dict(), "nnlight_fft_64.pth")
