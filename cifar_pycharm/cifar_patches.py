import math

import torch
import torch.nn as nn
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



# Check if GPU is available, and if not, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PatchMaker:
    def __init__(self, patch_size=8, stride=2):
        self.patch_size = patch_size
        self.stride = stride

    def __call__(self, img):


        batch_size, channels, height, width = img.shape

        out_imgs = []

        # Loop over each image in the batch.
        for b in range(batch_size):
            patches = []
            # Loop over channels and extract overlapping patches for each image.
            for c in range(channels):
                for i in range(0, height - self.patch_size + 1, self.stride):
                    for j in range(0, width - self.patch_size + 1, self.stride):
                        patch = img[b, c, i:i + self.patch_size, j:j + self.patch_size]
                        patches.append(patch)
            patches = torch.stack(patches)
            out_imgs.append(patches)

        # Stack all patches along a new axis.
        out_imgs = torch.stack(out_imgs).reshape(batch_size,-1).to(device)
        return out_imgs


transforms_cifar_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((64, 64)),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(degrees=10),
        #transforms.RandomCrop(64)
    ], p=0.3),


])

transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((64, 64)),

])

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root='./ndata', train=True, download=True, transform=transforms_cifar_train)
test_dataset = datasets.CIFAR10(root='./ndata', train=False, download=True, transform=transforms_cifar)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()



        self.block1 = nn.Sequential(
            nn.Linear(112*112*3, 80*80*3),
        )

        self.act_block1 = nn.Sequential(
            nn.BatchNorm1d(40 * 40 * 3),
            nn.ReLU(),
            nn.Dropout(0.15),
        )


        self.block2 = nn.Sequential(
            nn.Linear(64*64*3,64*64*3),

        )

        self.act_block2 = nn.Sequential(
            nn.BatchNorm1d(32 * 32 * 3),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.block3 = nn.Sequential(
            nn.Linear(96 * 96 * 3, 64 * 64 * 3),

        )

        self.act_block3 = nn.Sequential(
            nn.BatchNorm1d(32 * 32 * 3),
            nn.ReLU(),
            nn.Dropout(0.15),
        )




        self.patch_1 = PatchMaker(patch_size=8, stride=2)
        self.patch_2 = PatchMaker(patch_size=16, stride=8)
        self.patch_3 = PatchMaker(patch_size=16, stride=4)
        self.patch_4 = PatchMaker(patch_size=16, stride=16)

        self.maxpool = nn.MaxPool2d(2,2)
        self.avgpool = nn.AvgPool2d(2,2)

        self.classifier = nn.Linear(32*32*3,10)# dwn.GroupSum(k=10, tau=1/0.3)#nn.Linear(4300,num_classes)
        self.init_coeff = 1
        self._initialize_weights()



    def forward(self, x2):
        batch_size = x2.shape[0]
        x2 = x2.view(batch_size, -1)
        x2 = 2.0 * x2 - torch.tensor([1.0], device=x2.device)  # Normalize to [-1, 1] range


        patches = self.patch_2(x2.reshape(batch_size,3,64,64).float())
        x = self.block1(patches)
        x = self.maxpool(x.reshape(-1,3,80,80))
        x = self.act_block1(x.reshape(-1,3*40*40))

        patches = self.patch_2(x.reshape(-1,3,40,40))


        feat = self.block2(patches)
        feat = self.avgpool(feat.reshape(-1,3,64,64))
        feat = self.act_block2(feat.reshape(-1,3*32*32))

        patches = self.patch_4(feat.reshape(-1,3,32,32))

        x = self.classifier(patches.reshape(-1,3*32*32))

        return feat.reshape(-1,3*32*32),x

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


def compute_graph(features):
    """
    Given a feature tensor of shape (batch_size, feature_dim),
    normalize each feature vector and compute the cosine similarity
    matrix between all pairs in the batch.
    """
    norm_features = F.normalize(features, p=2, dim=1)  # Normalize along feature dim.
    # Compute similarity graph: each element is the cosine similarity between two samples.
    graph = torch.matmul(norm_features, norm_features.t())
    return graph


def train(model, train_loader, epochs, learning_rate, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            # Split inputs into x1 and x2
            #x1,x2, ranges = inputs[0].to(device), inputs[1].to(device),inputs[2].to(device)
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            # inputs = inputs.to(device)
            #outputs = model(x1, x2,ranges)  # Outputs are raw logits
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
            # Split inputs into x1 and x2
            #x1,x2, ranges = inputs[0].to(device), inputs[1].to(device),inputs[2].to(device)
            inputs = inputs.to(device)
            labels = labels.to(device)
            # inputs = inputs.to(device)
            #features, outputs = model(x1, x2,ranges)  # Outputs are raw logits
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
