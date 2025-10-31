import torch
import torchvision
import torchvision.transforms as transforms

# -------------------------------
# 1. Load CIFAR-10 dataset
# -------------------------------

# Transform: convert images to tensors (scaling to [0,1])
transform = transforms.Compose([transforms.ToTensor()])

# Download and load the training and test sets
trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)
testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)

# For demonstration purposes, we use a batch loader that returns all data at once.
# (If memory is an issue, consider using a subset of the data.)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset), shuffle=False)
testloader = torch.utils.data.DataLoader(testset, batch_size=len(testset), shuffle=False)

# Get all training data
train_images, train_labels = next(iter(trainloader))
test_images, test_labels = next(iter(testloader))

# Flatten each image to a 3072-dimensional vector (CIFAR-10 images are 32x32x3)
train_images = train_images.view(train_images.size(0), -1)  # shape: (50000, 3072)
test_images = test_images.view(test_images.size(0), -1)  # shape: (10000, 3072)

# -------------------------------
# 2. Perform PCA using PyTorch SVD
# -------------------------------

# First, center the training data (and use the same mean to center test data)
mean = train_images.mean(dim=0, keepdim=True)
train_images_centered = train_images - mean
test_images_centered = test_images - mean

# Compute the SVD of the centered training data.
# Note: torch.linalg.svd returns U, S, Vh such that:
#       X = U @ diag(S) @ Vh   where Vh has shape (d, d)
# We set full_matrices=False to compute the economy SVD.
U, S, Vh = torch.linalg.svd(train_images_centered, full_matrices=False)

# Choose the number of principal components to retain.
n_components = 100  # You can adjust this number.
# The principal components are given by the first `n_components` rows of Vh.
components = Vh[:n_components, :]  # shape: (n_components, 3072)

# Project both training and test data onto the PCA subspace.
# (Note: projection is done by X_centered @ components.T)
train_reduced = train_images_centered @ components.T  # shape: (50000, n_components)
test_reduced = test_images_centered @ components.T  # shape: (10000, n_components)


# -------------------------------
# 3. Implement and run KNN classification
# -------------------------------

def knn_predict(test_data, train_data, train_labels, k=5):
    """
    A simple KNN classifier using Euclidean distance.

    Args:
        test_data (Tensor): shape (N_test, n_features)
        train_data (Tensor): shape (N_train, n_features)
        train_labels (Tensor): shape (N_train,) containing integer class labels
        k (int): number of nearest neighbors

    Returns:
        Tensor: predicted labels for the test data (shape: (N_test,))
    """
    # Compute squared Euclidean distances.
    # Use the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y
    test_sq = torch.sum(test_data ** 2, dim=1, keepdim=True)  # (N_test, 1)
    train_sq = torch.sum(train_data ** 2, dim=1).unsqueeze(0)  # (1, N_train)
    cross_term = 2 * (test_data @ train_data.T)  # (N_test, N_train)
    distances = test_sq + train_sq - cross_term  # shape: (N_test, N_train)

    # For each test example, find the indices of the k smallest distances.
    # We use negative distances with topk because topk returns the largest values.
    _, knn_indices = torch.topk(-distances, k, dim=1)  # (N_test, k)

    # Gather the labels of the k nearest neighbors.
    knn_labels = train_labels[knn_indices]  # shape: (N_test, k)

    # For each test sample, determine the most frequent class among its k neighbors.
    # (We use a simple loop for clarity; vectorized solutions are possible.)
    pred_labels = []
    for neighbor_labels in knn_labels:
        counts = torch.bincount(neighbor_labels, minlength=10)  # CIFAR-10 has 10 classes.
        pred_label = torch.argmax(counts)
        pred_labels.append(pred_label)
    pred_labels = torch.stack(pred_labels)
    return pred_labels


# Choose the number of neighbors.
k = 10

# Run the KNN classifier on the PCA-reduced test set.
predicted_labels = knn_predict(test_reduced, train_reduced, train_labels, k=k)

# Compute classification accuracy.
accuracy = (predicted_labels == test_labels).float().mean().item()
print("Test Accuracy: {:.2f}%".format(accuracy * 100))
