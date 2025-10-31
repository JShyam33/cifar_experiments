import os
import random
from copy import copy
from pathlib import Path

import cv2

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
from torch.nn import CrossEntropyLoss
from torch.utils.data import Subset
from torchvision import datasets
import torchvision.transforms.functional as F
import numpy as np
from ultralytics.models import yolo
from ultralytics.nn import BaseModel, ClassificationModel
from ultralytics.nn.modules import Conv, Conv2, DWConv
from ultralytics.utils.loss import v8ClassificationLoss
from ultralytics.utils.torch_utils import is_parallel, torch_distributed_zero_first, fuse_conv_and_bn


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

        h, s, v = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]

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
    def __init__(self, cmin, cmax, target_size, interpolation=3):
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


def train_model(model, train_loader, val_loader, initial_lr, momentum, weight_decay, criterion, device):
    """
    Trains the model using SGD with Nesterov momentum. The learning rate is halved if the
    validation loss does not drop for 10 epochs in a row (but not within 8 epochs after a reduction).
    Training stops if the validation loss fails to drop for 30 epochs in a row or if the learning
    rate has been reduced by more than a factor of 2000.
    """
    # Create the SGD optimizer with Nesterov momentum.
    optimizer = optim.SGD(model.parameters(), lr=initial_lr, momentum=momentum, nesterov=True,
                          weight_decay=weight_decay)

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


def train_knowledge_distillation(teacher, student, train_loader, epochs, learning_rate, T, soft_target_loss_weight,
                                 ce_loss_weight, graph_weight, device, momentum):
    ce_loss = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    optimizer = optim.SGD(student.parameters(), lr=learning_rate, momentum=momentum)

    teacher.eval()  # Teacher set to evaluation mode
    student.train()  # Student to train mode

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            for i in range(len(inputs)):
                inputs[i] = inputs[i].to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # Forward pass with the teacher model - do not save gradients here as we do not change the teacher's weights
            with torch.no_grad():
                teacher_logits, teacher_features = teacher(inputs[0])

                teacher_logits = nn.functional.softmax(teacher_logits / T, dim=-1)

            # Forward pass with the student model
            student_logits = student(inputs)

            # Compute the graph representations.
            # teacher_graph = compute_graph(teacher_features)
            # student_graph = compute_graph(student_features)

            # Graph-based distillation loss: match the student graph to the teacher graph.
            #loss_graph = mse_loss_fn(student_graph, teacher_graph)

            # Soften the student logits by applying softmax first and log() second
            soft_targets = nn.functional.softmax(teacher_logits / T, dim=-1)
            soft_prob = student_logits  # nn.functional.log_softmax(student_logits / T, dim=-1)

            # Calculate the soft targets loss. Scaled by T**2 as suggested by the authors of the paper "Distilling the knowledge in a neural network"
            soft_targets_loss = torch.sum(soft_targets * (soft_targets - soft_prob)) / soft_prob.size()[0] * (T ** 2)

            # Calculate the true label loss
            label_loss = ce_loss(student_logits, labels)

            # Weighted sum of the two losses
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss

            loss.backward()
            #torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader)}")


def train(model, train_loader, epochs, learning_rate, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            # Split inputs into x1 and x2
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            # inputs = inputs.to(device)
            outputs = model(inputs)  # Outputs are raw logits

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

            inputs = inputs.to(device)
            labels = labels.to(device)
            #inputs = inputs.to(device)
            inputs = inputs.half()

            outputs = model(inputs)  # Outputs are raw logits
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


class ThermometerEncoder(nn.Module):
    def __init__(self, size=64, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = size

    def __call__(self, img_orig, *args, **kwargs):
        # Expect img_orig to be a batch of images: shape (B, 3, H, W)
        # Convert to NumPy array (assumes tensor is on CPU)
        img_np = img_orig.cpu().numpy()  # shape: (B, 3, H, W)
        B, C, H, W = img_np.shape

        # Compute per-image, per-channel minimum and maximum values: shape (B, 3, 1, 1)
        mins = img_np.min(axis=(2, 3), keepdims=True)
        maxs = img_np.max(axis=(2, 3), keepdims=True)
        ranges = maxs - mins

        # Create 10 equally spaced thresholds for each image and channel.
        # For each (B, C) pair, thresholds are computed as linspace(min, max, 10)

        # Broadcast to shape: (B, 3, 10)


        # Compute thermometer encoding.
        # Expand dimensions to compare each pixel with the 10 thresholds.
        # img_np: (B, 3, H, W) -> (B, 3, 1, H, W)
        # thresholds: (B, 3, 10) -> (B, 3, 10, 1, 1)
        out_np = np.zeros((B, 3, 10, H, W), dtype=np.float32)

        for i in range(B):
            t = np.linspace(mins[i], maxs[i], 10, endpoint=True).reshape(3, 10)  # shape (10,)
            im = np.zeros(( 3, 10, H, W), dtype=np.float32)
            for c in range(3):
                im[c,:,:] = (img_np[i, c, None, :, :] <= t[c, :, None, None]).astype(np.float32)
            out_np[i] = im

        # Now out_np has shape: (B, 3, 10, H, W)

        # For channels where the image is constant (range == 0), set the encoding to all zeros.
        constant_mask = (ranges[..., 0, 0] == 0)  # shape: (B, 3)
        for i in range(B):
            for c in range(C):
                if constant_mask[i, c]:
                    out_np[i, c, :, :, :] = 0

        # Convert back to a torch tensor and permute to shape (B, 3, H, W, 10)
        out_tensor = torch.from_numpy(out_np.transpose(0, 1, 3, 4, 2)).to(img_orig.dtype).to(device)
        return out_tensor #[torch.from_numpy(img_orig.numpy()), out_tensor,torch.from_numpy(ranges)]

    # def __call__(self, img_orig, *args, **kwargs):
    #     # Convert input tensor to NumPy array and reshape to (C, H, W)
    #     img_np = img_orig.numpy().reshape(3, self.size, self.size)
    #
    #     # Compute per-channel minimum and maximum values, shape (C, 1, 1)
    #     mins = img_np.min(axis=(1, 2), keepdims=True)
    #     maxs = img_np.max(axis=(1, 2), keepdims=True)
    #     ranges = maxs - mins
    #
    #     # Normalize each channel; avoid division by zero by temporarily substituting 1
    #     #normalized = (img_np - mins) / np.where(ranges == 0, 1, ranges)
    #
    #     # Create 10 equally spaced thresholds in the normalized [0, 1) interval
    #     thresholds = np.linspace(mins, maxs, 10, endpoint=True).reshape(3, 10)  # shape (10,)
    #
    #     # Compute thermometer encoding using broadcasting:
    #     # For each channel, compare the normalized pixel values against all thresholds at once.
    #     # This produces an array of shape (C, 10, H, W)
    #     out_np = np.zeros((3, 10, self.size, self.size), dtype=np.float32)
    #     for c in range(3):
    #         out_np[c] = (img_np[c, None, :, :] <= thresholds[c].reshape(1, 10, 1, 1)).astype(np.float32)
    #
    #     # For channels where the original image was constant (range == 0), set encoding to zeros
    #     constant_mask = (ranges.reshape(-1) == 0)
    #     out_np[constant_mask] = 0
    #
    #     # Convert to a torch tensor and adjust shape to (C, H, W, 10)
    #     out_tensor = torch.from_numpy(out_np.transpose(0, 2, 3, 1)).float()
    #     return out_tensor  #[torch.from_numpy(img_orig.numpy()), out_tensor,torch.from_numpy(ranges)]


class nn_light(nn.Module):

    def __init__(self, num_classes):
        super(nn_light, self).__init__()
        self.criterion = v8ClassificationLoss()

        # self.classifier_1 = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(64 * 64 * 3, 64 * 64 * 3),
        #     nn.BatchNorm1d(64 * 64 * 3),
        #     nn.ReLU(),
        #
        #
        #     nn.Linear(64 * 64 * 3, 64 * 64 * 2),
        #     nn.BatchNorm1d(64 * 64 * 2),
        #     nn.ReLU(),
        #     #nn.Dropout(0.2),
        #     nn.Linear(64 * 64 * 2, 64 * 64 * 1),
        #     nn.BatchNorm1d(64 * 64 * 1),
        #     nn.ReLU(),
        #     #nn.Dropout(0.15),
        #     nn.Linear(64 * 64 * 1, 64 * 64 * 1),
        #     nn.BatchNorm1d(64 * 64 * 1),
        #     nn.ReLU(),
        #     #nn.Dropout(0.1),
        #     nn.Linear(64 * 64 * 1, 64 * 64 * 2),
        #     nn.BatchNorm1d(64 * 64 * 2),
        #     nn.ReLU(),
        #     #nn.Dropout(0.05),
        #     nn.Linear(64 * 64 * 2, 64 * 64 * 3),
        #     nn.BatchNorm1d(64 * 64 * 3),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #     nn.Linear(64 * 64 * 3, 64 * 64 * 4),
        #     nn.BatchNorm1d(64 * 64 * 4),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #     nn.Linear(64 * 64 * 4, 64 * 64 * 4),
        #     nn.BatchNorm1d(64 * 64 * 4),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #
        #     nn.Linear(64 * 64 * 4, num_classes),
        #
        # )
        self.block_start = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 3 * 10, 10946),
            nn.BatchNorm1d(10946),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        #self.block_feat_1 = nn.Sequential(nn.Linear(2584, 4181),nn.BatchNorm1d(4181),nn.ReLU())
        #self.block_feat_2 = nn.Sequential(nn.Linear(4181, 6765),nn.BatchNorm1d(6765),nn.ReLU())
        #self.block_feat_3 = nn.Sequential(nn.Linear(6765, 10946),nn.BatchNorm1d(10946),nn.ReLU())
        #self.block_feat_4 = nn.Sequential(nn.Linear(10946, 17711),nn.BatchNorm1d(17711),nn.ReLU())

        self.block_feat_5 = nn.Sequential(nn.Linear(377, 610),nn.BatchNorm1d(610),nn.ReLU())
        self.block_feat_6 = nn.Sequential(nn.Linear(610, 987),nn.BatchNorm1d(987),nn.ReLU())
        self.block_feat_7 = nn.Sequential(nn.Linear(987, 1597),nn.BatchNorm1d(1597),nn.ReLU())
        self.block_feat_8 = nn.Sequential(nn.Linear(1597, 2584),nn.BatchNorm1d(2584),nn.ReLU())

        self.block_feat_1 = nn.Sequential(nn.Linear(2584, 1597), nn.BatchNorm1d(1597), nn.ReLU())
        self.block_feat_2 = nn.Sequential(nn.Linear(1597, 987), nn.BatchNorm1d(987), nn.ReLU())
        self.block_feat_3 = nn.Sequential(nn.Linear(987, 610), nn.BatchNorm1d(610), nn.ReLU())
        self.block_feat_4 = nn.Sequential(nn.Linear(610, 377), nn.BatchNorm1d(377), nn.ReLU())

        
        self.block_end = nn.Sequential(
            nn.Linear(10946,4181),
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
        #self._initialize_weights()

    def forward(self, batch, *args, **kwargs):

        if isinstance(batch, dict):
            dtype = batch["img"].dtype
            batch["img"] = (batch["img"] * 255).to(torch.uint8)
            batch["img"] = self.thermometer(batch["img"]).to(dtype)
        else:
            dtype = batch.dtype
            batch = (batch * 255).to(torch.uint8)
            batch = self.thermometer(batch).to(dtype)
        x2 = self.block_start(batch["img"] if isinstance(batch, dict) else batch)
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

        # x = self.classifier_1(batch["img"][0] if isinstance(batch, dict) else batch[0])
        x = nn.functional.softmax(ox1, dim=-1)

        return self.criterion(x, batch) if isinstance(batch, dict) else x

    # def warmup(self,imgsz=(1 ,3,640,640)):
    #     warmup_types = self.pt, self.jit, self.onnx, self.engine, self.saved_model, self.pb, self.triton, self.nn_module
    #     imgsz = (1, 3, 64, 64,10)
    #     if any(warmup_types) and (self.device.type != "cpu" or self.triton):
    #         im = torch.empty(*imgsz, dtype=torch.half if self.fp16 else torch.float, device=self.device)  # input
    #         for _ in range(2 if self.jit else 1):
    #             self.forward(im)  # warmup

    def init_criterion(self):
        return v8ClassificationLoss()

    def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        preds = self.forward(batch["img"]) if preds is None else preds
        return self.criterion(preds, batch)

    def fuse(self, verbose=True):
        """
        Fuse the `Conv2d()` and `BatchNorm2d()` layers of the model into a single layer, in order to improve the
        computation efficiency.

        Returns:
            (nn.Module): The fused model is returned.
        """
        # if not self.is_fused():
        #     pass

        return self


    #def _initialize_weights(self):
        # Initialize convolutional and linear layers using Xavier initialization.
    #    for m in self.modules():
    #        if isinstance(m, nn.Conv2d):
    #            nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
    #            if m.bias is not None:
    #                nn.init.zeros_(m.bias)
    #        elif isinstance(m, nn.Linear):
    #            nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
    #            if m.bias is not None:
    #                nn.init.zeros_(m.bias)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transforms_cifar_train = transforms.Compose([

    #HSVTransform(Dh, Ds, Dv, As, Av),
    #transforms.RandomHorizontalFlip(0.5),
    #RandomCrop(24, 32, 32, 3),
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    #transforms.Resize((32, 32)),
    transforms.Resize((64, 64),interpolation=transforms.InterpolationMode.BILINEAR),
    # Mytransform,
    #Normalize(),
    #ThermometerEncoder(32)

])

transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    #transforms.Resize((32, 32)),

    transforms.Resize((64, 64),interpolation=transforms.InterpolationMode.BILINEAR),
    # Mytransform,
    #Normalize(),
    #ThermometerEncoder(32)
])

batch = 128
pwd = os.getcwd()

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root=pwd + '/ndata', train=True, download=True, transform=transforms_cifar_train)
val_dataset = datasets.CIFAR10(root=pwd + '/ndata', train=False, download=True, transform=transforms_cifar)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch, shuffle=True, num_workers=2)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch, shuffle=False, num_workers=2, )

from ultralytics import YOLO
from ultralytics.models.yolo.classify import ClassificationTrainer


def coallate_fn(batch):
    out_ = {}
    out_["img"] = torch.stack(
        [x[0] for x in batch])  #[torch.from_numpy(np.array([x[0][i] for x in batch])) for i in range(3)]
    out_["cls"] = torch.tensor([x[1] for x in batch])
    return out_


class CustomTrainer(ClassificationTrainer):
    # def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
    #     with torch_distributed_zero_first(rank):  # init dataset *.cache only once if DDP
    #         dataset = self.build_dataset(dataset_path, mode)
    #     if mode == "train":
    #         train_dataset = datasets.CIFAR10(root=pwd + '/ndata', train=True, download=True,
    #                                          transform=transforms_cifar_train)
    #
    #         loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2,
    #                                              collate_fn=coallate_fn)
    #     else:
    #         val_dataset = datasets.CIFAR10(root=pwd + '/ndata', train=False, download=True, transform=transforms_cifar)
    #         loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=2,
    #                                              collate_fn=coallate_fn)
    #     if mode != "train":
    #         if is_parallel(self.model):
    #             self.model.module.transforms = loader.dataset.transform
    #         else:
    #             self.model.transforms = loader.dataset.transform
    #     return loader

    #
    # def get_validator(self):
    #     """Returns an instance of ClassificationValidator for validation."""
    #     self.loss_names = ["loss"]
    #     val_dataset = datasets.CIFAR10(root=pwd + '/ndata', train=False, download=True, transform=transforms_cifar)
    #     loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=2,
    #                                          collate_fn=coallate_fn)
    #     return yolo.classify.ClassificationValidator(
    #         loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks
    #     )

    def get_model(self, cfg=None, weights=None, verbose=True):
        return nn_light(10)
    # def preprocess_batch(self, batch):
    #     """Preprocesses a batch of images and classes."""
    #
    #     for i in range(len(batch["img"])):
    #         batch["img"][i] = batch["img"][i].to(self.device)
    #
    #     batch["cls"] = batch["cls"].to(self.device)
    #     return batch
    # def preprocess_batch(self, batch):
    #     # CIFAR10 returns (inputs, targets); move them to device
    #     print(batch)
    #     inputs, targets = batch
    #     inputs = inputs.to(self.device)
    #     targets = targets.to(self.device)
    #     return inputs, targets
    # def run_batch(self, batch):
    #     # Override run_batch so that only inputs are passed to the model
    #     inputs, targets = self.preprocess_batch(batch)
    #     outputs = self.model(inputs)
    #     # If the model returns more than two values, take only the first two.
    #     if isinstance(outputs, (tuple, list)) and len(outputs) > 2:
    #         loss, loss_items, _ = outputs
    #     else:
    #         loss, loss_items = outputs
    #     self.loss, self.loss_items = loss, loss_items
    #     # Optionally, you can return them if needed by the training loop.
    #     return loss, loss_items


# Load a model
model = YOLO("yolo11n-cls.pt", task="classify").to(
    device)  # load a pretrained model (recommended for training) /home/sjoshi/NewQuantYolo/runs/classify/train89/weights/best.pt

#model.train( data="cifar10", epochs=2, batch=128, imgsz=64, workers=8)


#train(model, train_loader,50,0.001,device)
# Train the model

#Teacher model
#nn_deep = model.model.to(device)

# del model
# del results
#Student model
#nn_light_state = torch.load("nn_light_orig_fisher_upscale.pth",map_location=torch.device('cpu'))


# ensemble = TeacherEnsemble(num_models=16, num_classes=10)
# ensemble.to(device)

light = nn_light(10)#torch.load("", map_location=device)  #/home/sjoshi/NewQuantYolo/runs/classify/train108/weights/
light.yaml = {"name": "nn_light", "nc": 10}
model.model = light

# Train using the same data configuration and augmentation as the original YOLO setup
model.train(trainer=CustomTrainer, data="cifar10", epochs=50, batch=128, imgsz=32, workers=8,momentum=0.9)

# train_knowledge_distillation(teacher=nn_deep, student=light, train_loader=train_loader, epochs=50,
#                              learning_rate=0.0013, T=2, soft_target_loss_weight=0.25, ce_loss_weight=0.75,
#                              graph_weight=0.1,
#                              device=device, momentum=0.91)
#train_model(ensemble, train_loader, val_loader, initial_lr=0.1, momentum=0.9, criterion=nn.CrossEntropyLoss(), device=device)
#test(model, val_loader, device)
# Save the trained ensemble model to a file.

torch.save(model.model, "light_model.pt")
