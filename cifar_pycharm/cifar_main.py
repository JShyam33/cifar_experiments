import os
import random
from pathlib import Path

import cv2
import ray
import scipy
import torch.nn as nn
import torch.optim as optim
import torch
import torchvision
import torchvision.transforms as transforms
from PIL.Image import Image
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
import pyarrow
from sklearn.mixture import GaussianMixture
from torch.utils.data import Subset
from torchvision import datasets
import torchvision.transforms.functional as F
import numpy as np

import ray.train
from ray.tune import Callback
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.bayesopt import BayesOptSearch
from ray import  tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune import stopper
from ray import train, tune


class HSVTransform(object):
    def __init__(self, Dh, Ds, Dv, As, Av):
        self.Dh = Dh
        self.Ds = Ds
        self.Dv = Dv
        self.As = As
        self.Av = Av

    def __call__(self, img):
        img_tensor = F.to_tensor(img).reshape((32, 32, 3))

        img_hsv = rgb_to_hsv(img_tensor)

        delta_h = random.uniform(-self.Dh, self.Dh)
        delta_s = random.uniform(-self.Ds, self.Ds)
        delta_v = random.uniform(-self.Dv, self.Dv)

        scale_s = random.uniform(1.0 / (1.0 + self.As), 1.0 + self.As)
        scale_v = random.uniform(1.0 / (1.0 + self.Av), 1.0 + self.Av)

        h, s, v = img_hsv[ :, :,0], img_hsv[ :, :,1], img_hsv[ :, :,2]

        h = torch.tensor((h + delta_h) % 1.0)

        s = torch.clip(torch.tensor(s + delta_s), 0.0, 1.0)
        s = torch.clip(s * scale_s, 0.0, 1.0)

        v = torch.clip(torch.tensor(v + delta_v), 0.0, 1.0)
        v = torch.clip(v * scale_v, 0.0, 1.0)

        hsv_adjusted = torch.stack([h, s, v], dim=2)
        rgb_adjusted = hsv_to_rgb(hsv_adjusted)

        img_out = F.to_pil_image(rgb_adjusted)

        return img_out

class RandomCrop(object):
    def __init__(self,cmin, cmax, target_size, interpolation=3):
        self.cmin = cmin
        self.cmax = cmax
        self.target_size = target_size
        self.interpolation = interpolation

    def __call__(self, img):
        w, h = img.size

        S = random.randint(self.cmin, self.cmax)
        max_x = w - S
        max_y = h - S

        x = random.randint(0, max_x) if max_x > 0 else 0
        y = random.randint(0, max_y) if max_y > 0 else 0

        img_crop = img.crop((x, y, x + S, y + S))

        img_resized = img_crop.resize((self.target_size, self.target_size), self.interpolation)

        return img_resized

class Normalize(object):
    def __call__(self, img_lis):
        img_tensor = img_lis[0]
        mean = img_tensor.mean()
        std = img_tensor.std()
        if std < 1e-6:
            std = 1e-6
        img_tensor = (img_tensor - mean) / std
        img_lis[0] = img_tensor
        return img_lis

# Below we are preprocessing data for CIFAR-10. We use an arbitrary batch size of 128.

transform = transforms.Compose([
    #transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
    transforms.ToTensor(),  # Convert to a PyTorch tensor
    transforms.Resize((32, 32)),  # Resize to 32x32
    Normalize()
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize to [-1, 1] range
])

# Load CIFAR-10 dataset (training data in this example)
dataset = datasets.CIFAR10(
    root='./data',  # Directory to store/load the dataset
    train=True,     # Load training set; set `train=False` for test set
    download=True,  # Download the dataset if not already downloaded
    transform=transform  # Apply the transformations
)




Dh = 0.06
Ds = 0.26
Dv = 0.20
As = 0.21
Av = 0.13




def train_epoch(model, train_loader, optimizer, criterion, device):
    """
    Performs one training epoch.
    """
    model.train()
    total_loss = 0.0
    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs[0].size(0)
    avg_loss = total_loss / len(train_loader.dataset)
    return avg_loss


def evaluate(model, val_loader, criterion, device):
    """
    Evaluates the model on the validation set and returns the average loss
    and accuracy.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs[0].size(0)

            # For classification tasks: count correct predictions.
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, initial_lr, momentum,weight_decay, criterion, device):
    """
    Trains the model using SGD with Nesterov momentum. The learning rate is halved if the
    validation loss does not drop for 10 epochs in a row (but not within 8 epochs after a reduction).
    Training stops if the validation loss fails to drop for 30 epochs in a row or if the learning
    rate has been reduced by more than a factor of 2000.
    """
    # Create the SGD optimizer with Nesterov momentum.
    optimizer = optim.SGD(model.parameters(), lr=initial_lr, momentum=momentum, nesterov=True,weight_decay=weight_decay)

    best_val_loss = float('inf')  # best (lowest) validation loss seen so far
    epochs_since_improvement = 0  # counter for epochs with no improvement in validation loss
    cooldown_counter = 0  # cooldown period counter after a learning rate reduction
    total_lr_reduction_factor = 1.0  # tracks how many times the LR has been halved (multiplied by 2 each time)

    epoch = 0
    while True:
        epoch += 1

        # Run one epoch of training.
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        # Evaluate on the validation set.
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch}: Train Loss = {train_loss:.4f} | Val Loss = {val_loss:.4f} | Val Acc = {val_accuracy * 100:.2f}%")

        # Check if validation loss improved.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_improvement = 0  # reset counter on improvement
        else:
            epochs_since_improvement += 1

        # If we are in a cooldown period, do not reduce LR; otherwise, check if 10 epochs passed.
        if cooldown_counter > 0:
            cooldown_counter -= 1
        else:
            if epochs_since_improvement >= 10:
                # Halve the learning rate for all parameter groups.
                for param_group in optimizer.param_groups:
                    param_group['lr'] /= 2
                    print("Reducing learning rate to:", param_group['lr'])
                total_lr_reduction_factor *= 2
                # Reset the no-improvement counter and start a cooldown period of 8 epochs.
                epochs_since_improvement = 0
                cooldown_counter = 8

        # Check stopping criteria:
        if epochs_since_improvement >= 30:
            print("Stopping training: Validation loss did not drop for 30 epochs in a row.")
            break
        if total_lr_reduction_factor > 2000:
            print("Stopping training: Learning rate reduced by a factor greater than 2000.")
            break

        train.report({"val_acc": val_accuracy, "val_loss": val_loss})
        # (Optional) You might also wish to set a maximum number of epochs.

    return model

#Teacher model
def sample_teacher_hyperparams():
    """
    Samples a set of hyperparameters for one teacher model.

    The four controller constants (C1, C2, C3, H1) are drawn uniformly from [0, 1] and then
    mapped linearly into the desired bounds.

    Returns a dictionary with the following keys:
      - conv1_filters: int, for conv1 (range: 50-500)
      - conv2_filters: int, for conv2 (range: 100-400)
      - conv3_filters: int, for conv3 (range: 50-500)
      - conv4_filters: int, for conv4 (range: 100-400)
      - conv5_filters: int, for conv5 (range: 50-300)
      - conv6_filters: int, for conv6 (range: 50-300)
      - conv7_filters: int, for conv7 (range: 100-300)
      - conv8_filters: int, for conv8 (range: 100-300)
      - fc_units: int, for both fully-connected layers (range: 512-1536)
      - dropout1: float, DOc1 ∈ [0.1, 0.3]
      - dropout2: float, DOc2 ∈ [0.25, 0.35]
      - dropout3: float, DOc3 ∈ [0.3, 0.44]
      - dropout_fc: float, DOf ∈ [0.2, 0.65]
    """
    # Sample controller constants uniformly in [0, 1]
    C1 = random.uniform(0, 1)
    C2 = random.uniform(0, 1)
    C3 = random.uniform(0, 1)
    H1 = random.uniform(0, 1)

    # Group 1: 2 conv layers
    conv1_filters = int(round(C1 * (96 - 32) + 32))  # maps to [50, 500]
    conv2_filters = int(round(C1 * (96 - 32) + 32))  # maps to [100, 400]

    # Group 2: 2 conv layers
    conv3_filters = int(round(C2 * (192 - 64) + 64))  # maps to [50, 500]
    conv4_filters = int(round(C2 * (192 - 64) + 64))  # maps to [100, 400]

    # Group 3: 4 conv layers
    conv5_filters = int(round(C3 * (384 - 128) + 128))  # maps to [50, 300]
    conv6_filters = int(round(C3 * (384 - 128) + 128))  # maps to [50, 300]
    conv7_filters = int(round(C3 * (384 - 128) + 128))  # maps to [100, 300]
    conv8_filters = int(round(C3 * (384 - 128) + 128))  # maps to [100, 300]

    # Fully connected layers (both hidden layers use the same number of units)
    fc_units = int(round(H1 * (1536 - 512) + 512))  # maps to [512, 1536]

    # Sample dropout rates from the specified ranges
    dropout1 = random.uniform(0.1, 0.3)  # DOc1
    dropout2 = random.uniform(0.25, 0.35)  # DOc2
    dropout3 = random.uniform(0.3, 0.44)  # DOc3
    dropout_fc = random.uniform(0.2, 0.65)  # DOf (used for both FC layers)

    return {
        'conv1_filters': conv1_filters,
        'conv2_filters': conv2_filters,
        'conv3_filters': conv3_filters,
        'conv4_filters': conv4_filters,
        'conv5_filters': conv5_filters,
        'conv6_filters': conv6_filters,
        'conv7_filters': conv7_filters,
        'conv8_filters': conv8_filters,
        'fc_units': fc_units,
        'dropout1': dropout1,
        'dropout2': dropout2,
        'dropout3': dropout3,
        'dropout_fc': dropout_fc,
    }


def train_knowledge_distillation(teacher, student, train_loader, epochs, learning_rate, T, soft_target_loss_weight, ce_loss_weight, device,momentum):
    ce_loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)

    teacher.eval()  # Teacher set to evaluation mode
    student.train() # Student to train mode

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            x1,x2, labels = inputs[0].to(device),inputs[1].to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward pass with the teacher model - do not save gradients here as we do not change the teacher's weights
            with torch.no_grad():
                teacher_logits = teacher(x1)[1]
                teacher_logits = nn.functional.softmax(teacher_logits / T, dim=-1)

            # Forward pass with the student model
            student_logits = student(x1,x2)

            #Soften the student logits by applying softmax first and log() second
            soft_targets = nn.functional.softmax(teacher_logits / T, dim=-1)
            soft_prob = nn.functional.log_softmax(student_logits / T, dim=-1)

            # Calculate the soft targets loss. Scaled by T**2 as suggested by the authors of the paper "Distilling the knowledge in a neural network"
            soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size()[0] * (T**2)

            # Calculate the true label loss
            label_loss = ce_loss(student_logits, labels)

            # Weighted sum of the two losses
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader)}")

def test(model, test_loader, device):
    model.to(device)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            # Split inputs into x1 and x2
            x1, x2 = inputs[0].to(device), inputs[1].to(device)
            labels = labels.to(device)
            #inputs = inputs.to(device)
            outputs = model(x1,x2)  # Outputs are raw logits
            _, predicted = torch.max(outputs, dim=1)  # Get class predictions

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy

class TeacherCNN(nn.Module):
    def __init__(self, hyperparams, num_classes=10):
        """
        Constructs one teacher model using the provided hyperparameters.
        """
        super(TeacherCNN, self).__init__()

        # Extract hyperparameters for convolutional layers
        conv1_filters = hyperparams['conv1_filters']
        conv2_filters = hyperparams['conv2_filters']
        conv3_filters = hyperparams['conv3_filters']
        conv4_filters = hyperparams['conv4_filters']
        conv5_filters = hyperparams['conv5_filters']
        conv6_filters = hyperparams['conv6_filters']
        conv7_filters = hyperparams['conv7_filters']
        conv8_filters = hyperparams['conv8_filters']
        fc_units = hyperparams['fc_units']
        dropout1_rate = hyperparams['dropout1']
        dropout2_rate = hyperparams['dropout2']
        dropout3_rate = hyperparams['dropout3']
        dropout_fc_rate = hyperparams['dropout_fc']
        init_coeff = hyperparams['init_coeff']

        # Group 1: 2 convolutional layers
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=conv1_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=conv1_filters, out_channels=conv2_filters, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32×32 -> 16×16
        self.dropout1 = nn.Dropout(p=dropout1_rate)

        # Group 2: 2 convolutional layers
        self.conv3 = nn.Conv2d(in_channels=conv2_filters, out_channels=conv3_filters, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(in_channels=conv3_filters, out_channels=conv4_filters, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 16×16 -> 8×8
        self.dropout2 = nn.Dropout(p=dropout2_rate)

        # Group 3: 4 convolutional layers
        self.conv5 = nn.Conv2d(in_channels=conv4_filters, out_channels=conv5_filters, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(in_channels=conv5_filters, out_channels=conv6_filters, kernel_size=3, padding=1)
        self.conv7 = nn.Conv2d(in_channels=conv6_filters, out_channels=conv7_filters, kernel_size=3, padding=1)
        self.conv8 = nn.Conv2d(in_channels=conv7_filters, out_channels=conv8_filters, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 8×8 -> 4×4
        self.dropout3 = nn.Dropout(p=dropout3_rate)

        # Fully-connected layers:
        # The flattened feature map size is: conv8_filters × 4 × 4.
        self.fc1 = nn.Linear(conv8_filters * 4 * 4, fc_units)
        self.fc2 = nn.Linear(fc_units, fc_units)
        self.fc3 = nn.Linear(fc_units, num_classes)
        self.dropout_fc = nn.Dropout(p=dropout_fc_rate)

        self.init_coeff = init_coeff

        # Initialize weights using Xavier/Glorot initialization
        self._initialize_weights()

    def forward(self, x):
        # Group 1
        x = nn.ReLU()(self.conv1(x))
        x = nn.ReLU()(self.conv2(x))
        x = self.pool1(x)
        x = self.dropout1(x)

        # Group 2
        x = nn.ReLU()(self.conv3(x))
        x = nn.ReLU()(self.conv4(x))
        x = self.pool2(x)
        x = self.dropout2(x)

        # Group 3
        x = nn.ReLU()(self.conv5(x))
        x = nn.ReLU()(self.conv6(x))
        x = nn.ReLU()(self.conv7(x))
        x = nn.ReLU()(self.conv8(x))
        x = self.pool3(x)
        x = self.dropout3(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully-connected layers
        x = nn.ReLU()(self.fc1(x))
        x = self.dropout_fc(x)
        x = nn.ReLU()(self.fc2(x))
        x = self.dropout_fc(x)
        logits = self.fc3(x)
        return logits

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


class TeacherEnsemble(nn.Module):
    def __init__(self, num_models=16, num_classes=10):
        """
        Constructs an ensemble of `num_models` teacher models.
        Each teacher is instantiated with its own set of hyperparameters.
        """
        super(TeacherEnsemble, self).__init__()
        self.models = nn.ModuleList()
        self.num_models = num_models
        for _ in range(num_models):
            hyperparams = sample_teacher_hyperparams()
            teacher_model = TeacherCNN(hyperparams, num_classes=num_classes)
            self.models.append(teacher_model)

    def forward(self, x):
        """
        Passes input `x` through all teacher models, averages their logits, and returns the average.
        """
        # Initialize the logits accumulator.
        logits_sum = None
        for model in self.models:
            logits = model(x)
            if logits_sum is None:
                logits_sum = logits
            else:
                logits_sum = logits_sum + logits
        avg_logits = logits_sum / self.num_models
        return avg_logits



class nn_light(nn.Module):
    def __init__(self, num_classes):
        super(nn_light, self).__init__()
        self.classifier_1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 3, 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, num_classes),

        )

    def forward(self, x):
        x = self.classifier_1(x)
        return x






#ensemble = TeacherEnsemble(num_models=16, num_classes=10)
#ensemble.to(device)

#light = nn_light(10).to(device)
#train_knowledge_distillation(teacher=ensemble, student=light, train_loader=train_loader, epochs=50, learning_rate=0.0013, T=2, soft_target_loss_weight=0.25, ce_loss_weight=0.75, device=device,momentum=0.68)
#train_model(ensemble, train_loader, val_loader, initial_lr=0.1, momentum=0.9, criterion=nn.CrossEntropyLoss(), device=device)
# val_loss, val_accuracy = evaluate(light, val_loader, nn.CrossEntropyLoss(), device)
# print(f"Val Loss = {val_loss:.4f} | Val Acc = {val_accuracy * 100:.2f}%")
# test(light, val_loader, device)
# # Save the trained ensemble model to a file.
# torch.save(light, "light_model.pt")

def train_fn(config):
    C1 = config["C1"].sample()
    C2 = config["C2"].sample()
    C3 = config["C3"].sample()
    H1 = config["H1"].sample()
    dropout1 = config["dropout1"].sample()
    dropout2 = config["dropout2"].sample()
    dropout3 = config["dropout3"].sample()
    dropout_fc = config["dropout_fc"].sample()
    init_coeff = config["init_coeff"].sample()

    # Group 1: 2 conv layers
    conv1_filters = int(round(C1 * (96 - 32) + 32))  # maps to [50, 500]
    conv2_filters = int(round(C1 * (96 - 32) + 32))  # maps to [100, 400]

    # Group 2: 2 conv layers
    conv3_filters = int(round(C2 * (192 - 64) + 64))  # maps to [50, 500]
    conv4_filters = int(round(C2 * (192 - 64) + 64))  # maps to [100, 400]

    # Group 3: 4 conv layers
    conv5_filters = int(round(C3 * (384 - 128) + 128))  # maps to [50, 300]
    conv6_filters = int(round(C3 * (384 - 128) + 128))  # maps to [50, 300]
    conv7_filters = int(round(C3 * (384 - 128) + 128))  # maps to [100, 300]
    conv8_filters = int(round(C3 * (384 - 128) + 128))  # maps to [100, 300]

    # Fully connected layers (both hidden layers use the same number of units)
    fc_units = int(round(H1 * (1536 - 512) + 512))  # maps to [512, 1536]

    hyperparams = {
        'conv1_filters': conv1_filters,
        'conv2_filters': conv2_filters,
        'conv3_filters': conv3_filters,
        'conv4_filters': conv4_filters,
        'conv5_filters': conv5_filters,
        'conv6_filters': conv6_filters,
        'conv7_filters': conv7_filters,
        'conv8_filters': conv8_filters,
        'fc_units': fc_units,
        'dropout1': dropout1,
        'dropout2': dropout2,
        'dropout3': dropout3,
        'dropout_fc': dropout_fc,
        'init_coeff': init_coeff
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = TeacherCNN(hyperparams, num_classes=10)
    teacher.to(device)

    Dh = config["Dh"].sample()
    Ds = config["Ds"].sample()
    Dv = config["Dv"].sample()
    As = config["As"].sample()
    Av = config["Av"].sample()

    batch = 128


    transforms_cifar_train = transforms.Compose([

        HSVTransform(Dh, Ds, Dv, As, Av),
        transforms.RandomHorizontalFlip(0.5),
        RandomCrop(24, 32, 32, 3),
        transforms.ToTensor(),

        # transforms.Resize((128, 128),interpolation=transforms.InterpolationMode.BILINEAR),
        # Mytransform,
        Normalize(),

    ])

    transforms_cifar = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Resize((128, 128),interpolation=transforms.InterpolationMode.BILINEAR),
        # Mytransform,
        Normalize(),
    ])

    # Loading the CIFAR-10 dataset:
    train_dataset = datasets.CIFAR10(root='/home/sjoshi/cifar_new/ndata', train=True, download=True, transform=transforms_cifar_train)
    val_dataset = datasets.CIFAR10(root='/home/sjoshi/cifar_new/ndata', train=False, download=True, transform=transforms_cifar)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch, shuffle=False, num_workers=2, )

    initial_lr = config["initial_lr"].sample()
    momentum = config["momentum"]
    weight_decay = config["weight_decay"].sample()

    model = train_model(teacher,train_loader,val_loader,initial_lr,momentum,weight_decay,nn.CrossEntropyLoss(),device)

ray.init(address="auto")



# Define hyperparameter search space
search_space = {
    "x": tune.uniform(0.3, 4.6),
    "initial_lr": tune.loguniform(0.01, 0.05),
    "momentum": tune.uniform(0.8, 0.1),
    "weight_decay": tune.loguniform(5e-5, 4e-4),
    "init_coeff": tune.uniform(0.8, 1.35),

    "C1": tune.uniform(0, 1),
    "C2": tune.uniform(0, 1),
    "C3": tune.uniform(0, 1),
    "H1": tune.uniform(0, 1),
    "dropout1": tune.uniform(0.1, 0.3),
    "dropout2": tune.uniform(0.25, 0.35),
    "dropout3": tune.uniform(0.3, 0.44),
    "dropout_fc": tune.uniform(0.2, 0.65),

    "Dh": tune.uniform(0.03, 0.11),
    "Ds": tune.uniform(0.2, 0.3),
    "Dv": tune.uniform(0, 0.2),
    "As": tune.uniform(0.2, 0.3),
    "Av": tune.uniform(0.03, 0.2),
}

algo = BayesOptSearch(metric="val_acc", mode="max",points_to_evaluate=[{"lr0":0.01578,"momentum":0.93099,"batch":64},{"lr0":0.011,"momentum":0.95638,"batch":64}])
algo = ConcurrencyLimiter(algo, max_concurrent=4)

# Configure the ASHA scheduler for efficient pruning
asha_scheduler = ASHAScheduler(
    metric="metrics/mAP50(B)",
    mode="max",
    grace_period=10,
    reduction_factor=5,
    time_attr="epoch",
    max_t=500
)

stopper = stopper.TrialPlateauStopper(metric="val_acc", mode="max", grace_period=7,std=0.02,num_results=5)

exp_dir = "./experiments"
if not os.path.exists(exp_dir):
    os.makedirs(exp_dir)
exp_run = 0
for dir in os.listdir(exp_dir):
    name, exp = dir.split("_")
    exp_run += 1

exp_path = exp_dir + "/exp_" + str(exp_run) + "/"
os.makedirs(exp_path)

trainable_with_resources = tune.with_resources(train_fn,{"cpu": 8, "gpu": 1})


# Run the hyperparameter tuning with Ray Tune
tuner = tune.Tuner(
    trainable_with_resources,
    param_space=search_space,
    tune_config=tune.TuneConfig(
        num_samples=1,
        search_alg=algo,
        reuse_actors=True
    ),
    run_config=ray.train.RunConfig(
        storage_path=Path(exp_path).resolve().as_posix(),
        storage_filesystem=pyarrow.fs.LocalFileSystem(use_mmap=False),
        checkpoint_config=ray.train.CheckpointConfig(
            checkpoint_at_end=False,
        ),
        failure_config=ray.train.FailureConfig(
            fail_fast=True,
        ),

    ),
)

res = tuner.fit()