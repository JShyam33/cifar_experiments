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


# Check if GPU is available, and if not, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MyCustomTransform(torch.nn.Module):
    def __init__(self, n_components=16):
        super().__init__()
        self.n_components = n_components
        self.gmm = None  # The GMM will be trained or loaded externally

    def train_gmm(self, descriptors):
        """
        Train a Gaussian Mixture Model (GMM) on the given descriptors.

        Args:
            descriptors (ndarray): Feature descriptors (e.g., SIFT descriptors).
        """
        gmm = GaussianMixture(n_components=self.n_components, covariance_type='diag', random_state=42)
        gmm.fit(descriptors)
        self.gmm = gmm

    def fisher_vector_encoding(self, descriptors):
        """
        Compute the Fisher Vector for the given descriptors using the trained GMM.

        Args:
            descriptors (ndarray): Feature descriptors.

        Returns:
            fv (ndarray): Fisher Vector representation.
        """
        if self.gmm is None:
            raise ValueError("GMM has not been trained. Train the GMM before encoding.")

        means = self.gmm.means_
        covariances = self.gmm.covariances_
        weights = self.gmm.weights_
        probs = self.gmm.predict_proba(descriptors)

        fv = []
        for k in range(self.n_components):
            mean_diff = descriptors - means[k]
            prob_weighted = probs[:, k][:, np.newaxis]
            fv_mean = np.sum(prob_weighted * mean_diff, axis=0) / np.sqrt(weights[k])
            fv_cov = np.sum(prob_weighted * (mean_diff ** 2 - covariances[k]), axis=0) / np.sqrt(2 * weights[k])
            fv.extend(fv_mean)
            fv.extend(fv_cov)
        return np.array(fv)

    def forward(self, img):
        """
        Compute the Fisher Vector of the input image.

        Args:
            img (Tensor): Input grayscale image (1 channel, shape [1, H, W]).
            label: Corresponding label (unchanged).

        Returns:
            fv (Tensor): Fisher Vector of the image.
            label: Unchanged label.
        """
        # Ensure input is a single-channel grayscale tensor
        img_orig = img.clone()
        img = np.mean(img.numpy(), axis=0, keepdims=True)
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)

        assert img.ndim == 3 and img.shape[0] == 1, "Input image must be grayscale with shape [1, H, W]"

        # Convert to numpy array for processing with OpenCV
        img_np = img.squeeze(0).cpu().numpy().astype(np.uint8)  # Shape: [H, W]

        # Compute dense SIFT features
        sift = cv2.SIFT_create()
        kp = [cv2.KeyPoint(x, y, 8) for y in range(0, img_np.shape[0], 8) for x in range(0, img_np.shape[1], 8)]
        _, descriptors = sift.compute(img_np, kp)

        # Ensure descriptors are available
        if descriptors is None or len(descriptors) == 0:
            raise ValueError("No descriptors could be extracted from the image.")

        # Compute Fisher Vector
        fv = self.fisher_vector_encoding(descriptors)

        # Convert Fisher Vector to a tensor
        fv_tensor = torch.from_numpy(fv).float()

        stack_np = [img_orig, fv_tensor]

        return stack_np
    
# Below we are preprocessing data for CIFAR-10. We use an arbitrary batch size of 128.

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
    transforms.ToTensor(),  # Convert to a PyTorch tensor
    transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1] range
])

# Load CIFAR-10 dataset (training data in this example)
dataset = datasets.CIFAR10(
    root='./data',  # Directory to store/load the dataset
    train=True,     # Load training set; set `train=False` for test set
    download=True,  # Download the dataset if not already downloaded
    transform=transform  # Apply the transformations
)

all_descriptors = []
for image, label in dataset:  # Unpack the image and label from the tuple
    # image is now a tensor, so convert to NumPy array for cv2
    image_np = image.squeeze(0).cpu().numpy().astype(np.uint8)
    kp = [cv2.KeyPoint(x, y, 8) for y in range(0, image_np.shape[0], 8) for x in range(0, image_np.shape[1], 8)]
    _, descriptors = cv2.SIFT_create().compute(image_np, kp)
    if descriptors is not None:
        all_descriptors.append(descriptors)
all_descriptors = np.vstack(all_descriptors)



# Train GMM
Mytransform = MyCustomTransform(n_components=1)
Mytransform.train_gmm(all_descriptors)

transforms_cifar_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((32, 32)),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(degrees=10),
        transforms.RandomCrop(32)
    ],p=0.3),
    Mytransform

])

transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((32, 32)),
    Mytransform
])

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root='./ndata', train=True, download=True, transform=transforms_cifar_train)
test_dataset = datasets.CIFAR10(root='./ndata', train=False, download=True, transform=transforms_cifar)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()
        self.classifier_1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32*3,4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300,4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300,num_classes),

        )

        self.classifier_2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256,1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(1024,1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(1024,num_classes),

        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_classes*2,num_classes),
            nn.BatchNorm1d(num_classes),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(num_classes,num_classes),
        )

    def forward(self, x1,x2):
        x1 = self.classifier_1(x1)
        x2 = self.classifier_2(x2)

        #probs_1 = F.softmax(x1, dim=-1)
        #probs_2 = F.softmax(x2, dim=-1)

        x = F.softmax(x1 + x2, dim=-1)
        #x = self.classifier(torch.cat((x1,x2),dim=1))
        return x
    
def train(model, train_loader, epochs, learning_rate, device):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            # Split inputs into x1 and x2
            x1, x2 = inputs[0].to(device), inputs[1].to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(x1, x2)  # Outputs are raw logits

            # Calculate loss without applying criterion
            loss = nn.functional.cross_entropy(outputs, labels)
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
            x1, x2 = inputs[0].to(device), inputs[1].to(device)
            labels = labels.to(device)

            outputs = model(x1, x2)  # Outputs are raw logits
            _, predicted = torch.max(outputs, dim=1)  # Get class predictions

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy

#nn_light = LightNN(10).to(device)
#train(nn_light,train_loader,20,0.003,device)
#acc = test(nn_light,test_loader,device)
#print(acc)
