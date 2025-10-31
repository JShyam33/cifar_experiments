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
from  torch.nn.modules.upsampling import Upsample
import scipy.fft
import pywt

# Check if GPU is available, and if not, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# class MyCustomTransform(torch.nn.Module):
#     def __init__(self, n_components=16):
#         super().__init__()
#         self.n_components = n_components
#         self.gmm = None  # The GMM will be trained or loaded externally
#
#     def train_gmm(self, descriptors):
#         """
#         Train a Gaussian Mixture Model (GMM) on the given descriptors.
#
#         Args:
#             descriptors (ndarray): Feature descriptors (e.g., SIFT descriptors).
#         """
#         gmm = GaussianMixture(n_components=self.n_components, covariance_type='diag', random_state=42)
#         gmm.fit(descriptors)
#         self.gmm = gmm
#
#     def fisher_vector_encoding(self, descriptors):
#         """
#         Compute the Fisher Vector for the given descriptors using the trained GMM.
#
#         Args:
#             descriptors (ndarray): Feature descriptors.
#
#         Returns:
#             fv (ndarray): Fisher Vector representation.
#         """
#         if self.gmm is None:
#             raise ValueError("GMM has not been trained. Train the GMM before encoding.")
#
#         means = self.gmm.means_
#         covariances = self.gmm.covariances_
#         weights = self.gmm.weights_
#         probs = self.gmm.predict_proba(descriptors)
#
#         fv = []
#         for k in range(self.n_components):
#             mean_diff = descriptors - means[k]
#             prob_weighted = probs[:, k][:, np.newaxis]
#             fv_mean = np.sum(prob_weighted * mean_diff, axis=0) / np.sqrt(weights[k])
#             fv_cov = np.sum(prob_weighted * (mean_diff ** 2 - covariances[k]), axis=0) / np.sqrt(2 * weights[k])
#             fv.extend(fv_mean)
#             fv.extend(fv_cov)
#         return np.array(fv)
#
#     def forward(self, img):
#         """
#         Compute the Fisher Vector of the input image.
#
#         Args:
#             img (Tensor): Input grayscale image (1 channel, shape [1, H, W]).
#             label: Corresponding label (unchanged).
#
#         Returns:
#             fv (Tensor): Fisher Vector of the image.
#             label: Unchanged label.
#         """
#         # Ensure input is a single-channel grayscale tensor
#         img_orig = img.clone()
#         # img_orig = torch.from_numpy(img_orig.numpy().transpose(1,2,0))
#         # img_orig = img_orig.reshape(3,32,32)
#         # img_orig = Upsample(scale_factor=4, mode='bilinear', align_corners=True)(img_orig.unsqueeze(0)).squeeze(0).reshape(3,128,128)
#         img = np.mean(img_orig.numpy(), axis=0, keepdims=True)
#         # img_orig = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_orig)
#
#         if not isinstance(img, torch.Tensor):
#             img = torch.from_numpy(img)
#         assert img.ndim == 3 and img.shape[0] == 1, "Input image must be grayscale with shape [1, H, W]"
#
#         # Convert to numpy array for processing with OpenCV
#         img_np = img.squeeze(0).cpu().numpy().astype(np.uint8)  # Shape: [H, W]
#
#         # Compute dense SIFT features
#         sift = cv2.SIFT_create()
#         kp = [cv2.KeyPoint(x, y, 8) for y in range(0, img_np.shape[0], 8) for x in range(0, img_np.shape[1], 8)]
#         _, descriptors = sift.compute(img_np, kp)
#
#         # Ensure descriptors are available
#         if descriptors is None or len(descriptors) == 0:
#             raise ValueError("No descriptors could be extracted from the image.")
#
#         # Compute Fisher Vector
#         fv = self.fisher_vector_encoding(descriptors)
#
#         # Convert Fisher Vector to a tensor
#         fv_tensor = torch.from_numpy(fv).float()
#
#         stack_np = [img_orig, fv_tensor]
#
#         return stack_np
#
# # Below we are preprocessing data for CIFAR-10. We use an arbitrary batch size of 128.
#
# transform = transforms.Compose([
#     #transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
#     transforms.ToTensor(),  # Convert to a PyTorch tensor
#     transforms.Resize((128, 128),interpolation=transforms.InterpolationMode.BILINEAR),  # Resize to 32x32
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize to [-1, 1] range
# ])
#
# # Load CIFAR-10 dataset (training data in this example)
# dataset = datasets.CIFAR10(
#     root='./data',  # Directory to store/load the dataset
#     train=True,     # Load training set; set `train=False` for test set
#     download=True,  # Download the dataset if not already downloaded
#     transform=transform  # Apply the transformations
# )
#
# all_descriptors = []
# for image, label in dataset:  # Unpack the image and label from the tuple
#     # image is now a tensor, so convert to NumPy array for cv2
#     image_np = image.squeeze(0).cpu().numpy().astype(np.uint8)
#     kp = [cv2.KeyPoint(x, y, 8) for y in range(0, image_np.shape[0], 8) for x in range(0, image_np.shape[1], 8)]
#     _, descriptors = cv2.SIFT_create().compute(image_np, kp)
#     if descriptors is not None:
#         all_descriptors.append(descriptors)
# all_descriptors = np.vstack(all_descriptors)
#
# # Train GMM
# Mytransform = MyCustomTransform(n_components=16)
# Mytransform.train_gmm(all_descriptors)

class ThermometerEncoder:
    def __init__(self):
        pass

    def __call__(self, img_orig, *args, **kwargs):
        # Convert input tensor to NumPy array and reshape to (C, H, W)
        img_np = img_orig.numpy().reshape(3, 64, 64)

        # Compute per-channel minimum and maximum values, shape (C, 1, 1)
        mins = img_np.min(axis=(1, 2), keepdims=True)
        maxs = img_np.max(axis=(1, 2), keepdims=True)
        ranges = maxs - mins



        # Normalize each channel; avoid division by zero by temporarily substituting 1
        #normalized = (img_np - mins) / np.where(ranges == 0, 1, ranges)

        # Create 10 equally spaced thresholds in the normalized [0, 1) interval
        thresholds = np.linspace(mins, maxs, 10, endpoint=True).reshape(3,10)  # shape (10,)

        # Compute thermometer encoding using broadcasting:
        # For each channel, compare the normalized pixel values against all thresholds at once.
        # This produces an array of shape (C, 10, H, W)
        out_np = np.zeros((3, 10, 64, 64), dtype=np.float32)
        for c in range(3):
            out_np[c] = (img_np[c, None, :, :] <= thresholds[c].reshape(1, 10, 1, 1)).astype(np.float32)

        # For channels where the original image was constant (range == 0), set encoding to zeros
        constant_mask = (ranges.reshape(-1) == 0)
        out_np[constant_mask] = 0

        # Convert to a torch tensor and adjust shape to (C, H, W, 10)
        out_tensor = torch.from_numpy(out_np.transpose(0, 2, 3, 1)).float()
        return [img_orig, out_tensor,ranges]





class WaveletTransform:
    """
    Custom transform that applies a single-level 2D discrete wavelet transform (DWT)
    on each channel of an input image. The coefficients (approximation and details)
    are flattened and concatenated into a 1D tensor.

    For CIFAR-10 images (32x32x3), each channel returns:
      - Approximation (cA): 16x16 = 256 values
      - Details (cH, cV, cD): each 16x16 = 256 values per detail
    Total per channel: 4 * 256 = 1024 values, so for 3 channels the output is 3072-dim.
    """

    def __init__(self, wavelet='db1', patch_size=8):
        self.wavelet = wavelet
        self.patch_size = patch_size

    def __call__(self, img):
        # Convert PIL Image to NumPy array
        #img_np = img.numpy()
        img_orig = img[0].numpy()
        img_np = img[1]


        # If the image is grayscale (2D), add a channel dimension.
        if img_np.ndim == 2:
            img_np = np.expand_dims(img_np, axis=2)



            # Get image dimensions. Handles both grayscale (H, W) and color images (H, W, C).
        h, w = img_np.shape[1] , img_np.shape[2]

        patch_size = self.patch_size

        patches = []


        # Loop over the image with a step equal to patch_size.
        # Only patches fully contained in the image are extracted.
        # for c in range(img_np.shape[0]):
        #     for i in range(0, int(h / patch_size) * 2 - 1):
        #         for j in range(0, int(w / patch_size) * 2 - 1):
        #             patch = img_np[c,i * int(patch_size / 2):(i * int(patch_size / 2)) + patch_size, j* int(patch_size / 2):(j * int(patch_size / 2)) + patch_size]
        #             patches.append(patch)

        for c in range(img_np.shape[0]):
            for i in range(0, int(h / patch_size)):
                for j in range(0, int(w / patch_size)):
                    patch = img_np[c,i * patch_size:(i + 1) * patch_size, j* patch_size:(j + 1) * patch_size]
                    patches.append(patch)




        # Stack patches along a new axis.
        patches = np.concatenate(patches)

        transformed_channels = []
        # Process each channel separately.
        
        # Perform a single-level 2D DWT.
        coeffs2 = pywt.dwt2(patches, self.wavelet, mode='reflect')
        cA, (cH, cV, cD) = coeffs2
        # Flatten and concatenate the coefficients for this channel.
        coeffs = np.concatenate([cA.flatten(), cH.flatten(), cV.flatten(), cD.flatten()])
        transformed_channels.append(coeffs)


        # Concatenate the channels to form one long vector.
        transformed = np.concatenate(transformed_channels)

        # Convert to a torch tensor (of type float) for model input.
        return [img_orig.reshape(3,64,64),torch.from_numpy(transformed).reshape(3,10,64,64).float(),img[2]]
class Normalize(object):
    def __init__(self, bins=256):
        self.bins = bins

    def __call__(self, img):
        img_tensor = img
        norm_img = img_tensor.numpy()
        mins = norm_img.min(axis=(1, 2), keepdims=True)
        maxs = norm_img.max(axis=(1, 2), keepdims=True)
        ranges = maxs - mins
        mean = img_tensor.mean()
        std = img_tensor.std()
        if std < 1e-6:
            std = 1e-6
        # Compute the absolute distance from the mean and then normalize.
        img_np = (img_tensor - mean) / std
        hist = np.zeros(256)
        if norm_img.ndim == 3:
            # Determine if channels are the last or first dimension.
            # Here we assume if the last dimension has 1, 3, or 4 channels, it's the channel axis.
            if norm_img.shape[2] in [1, 3, 4]:
                histograms = []
                for i in range(norm_img.shape[2]):
                    channel = norm_img[..., i]
                    h, _ = np.histogram(channel, bins=self.bins)
                    histograms.append(h)
                hist =  np.concatenate(histograms)
            # Otherwise, if channels are the first dimension (e.g. (C, H, W)).
            elif norm_img.shape[0] in [1, 3, 4]:
                histograms = []
                for i in range(norm_img.shape[0]):
                    channel = norm_img[i, ...]
                    h, _ = np.histogram(channel, bins=self.bins)
                    histograms.append(h)
                hist = np.concatenate(histograms)
            else:
                raise ValueError("Unsupported image shape for color channels.")
        elif norm_img.ndim == 2:
            # Grayscale image
            h, _ = np.histogram(norm_img, bins=self.bins)
            hist = h
        else:
            raise ValueError("Unsupported image dimensions.")
        return [img_np,hist ,ranges]

transforms_cifar_train = transforms.Compose([
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((64, 64)),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(degrees=10),
        transforms.RandomCrop(64)
    ], p=0.3),
    #ThermometerEncoder(),

    #WaveletTransform(),
    Normalize(bins=10),

    #transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR),
    #Mytransform,

])

transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    #transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((64, 64)),
    #ThermometerEncoder(),
    #transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR),
    #Mytransform,
    #WaveletTransform(),
    Normalize(bins=10),
])

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root='./ndata', train=True, download=True, transform=transforms_cifar_train)
test_dataset = datasets.CIFAR10(root='./ndata', train=False, download=True, transform=transforms_cifar)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.25):
        super(TransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x shape: (seq_len, batch, embed_dim)
        attn_output, _ = self.attn(x, x, x)
        x = x + attn_output
        x = self.norm1(x)
        ff_output = self.ff(x)
        x = x + ff_output
        x = self.norm2(x)
        return x




class UniformLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        """
        A linear layer that performs a standard (deterministic) linear transformation with fixed weights,
        but uses a randomly sampled bias on every forward pass. The bias is sampled from a uniform distribution
        parameterized by learnable bias_mean and bias_std.
        """
        super(UniformLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Deterministic weights
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))

        if bias:
            # Learnable parameters for the bias distribution
            self.bias_mean = nn.Parameter(torch.Tensor(out_features))
            self.bias_std = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias_mean', None)
            self.register_parameter('bias_std', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight normally (here we use Kaiming Normal)
        nn.init.kaiming_normal_(self.weight, nonlinearity='relu')

        if self.bias_mean is not None:
            # For bias mean, initialize with a uniform distribution
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_mean, -bound, bound)
            # Initialize bias_std to a small constant so the initial bias doesn't have too much spread
            nn.init.constant_(self.bias_std, 0.1)

    def forward(self, input):
        # Sample bias at every forward pass from a uniform distribution with bounds based on bias_mean and bias_std.
        if self.bias_mean is not None:
            lower_bound = self.bias_mean - math.sqrt(3) * self.bias_std.abs()
            upper_bound = self.bias_mean + math.sqrt(3) * self.bias_std.abs()
            bias_sample = lower_bound + (upper_bound - lower_bound) * torch.rand_like(self.bias_mean)
        else:
            bias_sample = None

        # Use the deterministic weight and the randomly sampled bias for the linear transformation.
        return nn.functional.linear(input, self.weight, bias_sample)

class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()

        self.num_classes = num_classes

        # self.flatten = nn.Flatten()
        #
        # self.reduction = nn.Sequential(
        #     nn.Linear(9408, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #
        # )



        # self.start_blocks = nn.ModuleList(nn.Sequential(
        #
        #
        #
        #     nn.Linear(4300,4300),
        #     nn.BatchNorm1d(4300),
        #     nn.SiLU(),
        #     nn.Dropout(0.25),
        #
        #
        #
        # ) for n in range(2))
        #
        # self.transform_1 = nn.Linear(8300, 4300)
        #
        # self.mid_blocks_1 = nn.ModuleList(nn.Sequential(
        #
        #     nn.Linear(4300, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.SiLU(),
        #     nn.Dropout(0.25),
        #
        # ) for n in range(2))
        # self.skip_transform_1 = nn.Linear(8300, 2300)
        # self.transform_2 = nn.Linear(4300, 2300)
        # self.mid_blocks_2 = nn.ModuleList(nn.Sequential(
        #
        #     nn.Linear(4300, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.SiLU(),
        #     nn.Dropout(0.25),
        #
        # ) for n in range(2))
        # self.skip_transform_2 = nn.Linear(8300, 530)
        # self.skip_transform_3 = nn.Linear(4300, 530)
        # self.transform_3 = nn.Linear(2300, 530)
        # self.end_blocks = nn.ModuleList(nn.Sequential(
        #
        #     nn.Linear(4300, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.SiLU(),
        #     nn.Dropout(0.25),
        #
        # ) for n in range(2))
        # self.end_blocks_last = nn.ModuleList(nn.Sequential(
        #
        #     nn.Linear(4300, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.SiLU(),
        #     nn.Dropout(0.25),
        #
        # ) for n in range(2))
        #
        # #
        # # self.divert_1 = nn.Parameter(torch.rand(size=[1]))
        # # self.divert_2 = nn.Parameter(torch.rand(size=[1]))
        # #
        # self.classifiers = nn.Linear(4300,num_classes)
        #
        # We will project the 4300-d vector to a sequence of tokens.
        # self.num_tokens = 128  # number of tokens (sequence length)
        # self.token_dim = 32  # dimension per token; note: 16 * 256 = 4096, a value near 4300.
        #
        # # Project features to tokens.
        # self.to_tokens = nn.Linear(9408, self.num_tokens * self.token_dim)
        # # A transformer block operating on tokens.
        # self.transformer_block = TransformerBlock(embed_dim=self.token_dim, num_heads=32, dropout=0.25)
        # # Project tokens back to the 4300-d space.
        # self.from_tokens = nn.Linear(self.num_tokens * self.token_dim, 9408)
        # # You might also consider a residual connection around the transformer block.

        # self.block_start = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(30720, 6765),
        #     nn.BatchNorm1d(6765),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        # )
        #
        # self.block_feat_1 = nn.Linear(6765, 4181)
        # self.block_feat_2 = nn.Linear(4181, 2584)
        # self.block_feat_3 = nn.Linear(2584, 1597)
        # self.block_feat_4 = nn.Linear(1597, 987)
        #
        # self.block_feat_5 = nn.Linear(987, 1597)
        # self.block_feat_6 = nn.Linear(1597, 2584)
        # self.block_feat_7 = nn.Linear(2584, 4181)
        # self.block_feat_8 = nn.Linear(4181, 6765)
        #
        # self.block_end = nn.Sequential(
        #     nn.BatchNorm1d(6765),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #     nn.Linear(6765, num_classes),
        # )

        self.classifier_1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 64 * 1 , 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, num_classes),
        )

        self.classifier_2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 64 *  1 , 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, num_classes),
        )

        self.flatten = nn.Flatten()
        self.classifier_3 = nn.Sequential(

            nn.Linear(12318 , 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, 4300),
            nn.BatchNorm1d(4300),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(4300, num_classes),
        )



        # self.classifier = nn.Sequential(
        #     nn.Linear(9408, num_classes)
        # )

        

        # self.classifier_2 = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(4096,8192),
        #     nn.BatchNorm1d(8192),
        #     nn.ReLU(),
        #     nn.Dropout(0.4),
        #
        #     nn.Linear(8192,4096),
        #     nn.BatchNorm1d(4096),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #
        #     nn.Linear(4096,num_classes),
        #
        # )

        # self.classifier_3 = nn.Sequential(
        #     nn.ReLU(),
        #     nn.Flatten(),
        #     nn.Linear(128 * 128 * 3, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #
        #     nn.Linear(4300, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.ReLU(),
        #     nn.Dropout(0.25),
        #
        #     nn.Linear(4300, num_classes),
        #
        # )

        # self.classifier = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(num_classes*2,num_classes),
        #     nn.BatchNorm1d(num_classes),
        #     nn.ReLU(),
        #     nn.Dropout(0.35),
        #
        #     nn.Linear(num_classes,num_classes),
        # )

    def forward(self, x1,x2,ranges):
        device = x1.device
        #x1 = self.reduction(self.flatten(x1))

        # tokens = self.to_tokens(self.flatten(x2))
        # tokens = tokens.view(x2.size(0), self.num_tokens, self.token_dim)
        # tokens = tokens.transpose(0, 1)
        # tokens = self.transformer_block(tokens)
        # tokens = tokens.transpose(0, 1).contiguous()
        # x_att = tokens.view(x2.size(0), -1)
        # x2 = x2 + self.from_tokens(x_att)

        # start_block = x1
        # for block in self.start_blocks:
        #     x1 = block(x1)
        #x1 = (x1 + start_block) / 2
        # mid_block_1 = x1
        # for block in self.mid_blocks_1:
        #     x1 = block(x1)

        #x1 = (x1 +start_block +  mid_block_1) / 3

        # tokens = self.to_tokens(x1)
        # tokens = tokens.view(x1.size(0), self.num_tokens, self.token_dim)
        # tokens = tokens.transpose(0, 1)
        # tokens = self.transformer_block(tokens)
        # tokens = tokens.transpose(0, 1).contiguous()
        # x_att = tokens.view(x1.size(0), -1)
        # x1 = x1 + self.from_tokens(x_att)

        # mid_block_2 = x1
        # for block in self.mid_blocks_2:
        #     x1 = block(x1)
        #x1 = (x1 + start_block + mid_block_1 + mid_block_2)/ 4

        # tokens = self.to_tokens(x1)
        # tokens = tokens.view(x1.size(0), self.num_tokens, self.token_dim)
        # tokens = tokens.transpose(0, 1)
        # tokens = self.transformer_block(tokens)
        # tokens = tokens.transpose(0, 1).contiguous()
        # x_att = tokens.view(x1.size(0), -1)
        # x1 = x1 + self.from_tokens(x_att)

        # end_block = x1
        # for block in self.end_blocks:
        #     x1 = block(x1)
        #x1 = (x1+ start_block ) / 2

        # tokens = self.to_tokens(x1)
        # tokens = tokens.view(x1.size(0), self.num_tokens, self.token_dim)
        # tokens = tokens.transpose(0, 1)
        # tokens = self.transformer_block(tokens)
        # tokens = tokens.transpose(0, 1).contiguous()
        # x_att = tokens.view(x1.size(0), -1)
        # x1 = x1 + self.from_tokens(x_att)
        # for block in self.end_blocks_last:
        #     x1 = block(x1)
        #ox1 = self.classifiers(x1)


        # index_1 = int(math.ceil(self.divert_1.item() * self.num_classes))  # Convert tensor to scalar
        # index_2 = int(math.ceil(self.divert_2.item() * self.num_classes))
        # x1 = self.blocks[index_1].to(device)(x1)  # Ensure module is on the same device
        # ox1 = self.classifiers[index_2].to(device)(x1)
        #x2 = self.classifier_2(x2)

        # x1_shape = x1.shape
        # fx1 = scipy.fft.dctn(x1.cpu().numpy(), norm='ortho')
        # with torch.no_grad():
        #     fx1 = torch.tensor(fx1.astype(np.float32)).to(device)
        # lfx2 = nn.Linear(128 * 128 * 3, 128 * 128 * 3, device=device)(fx1.reshape(-1, 128 * 128 * 3))
        # with torch.no_grad():
        #     ilfx2 = scipy.fft.idctn(lfx2.cpu().numpy())
        # ilfx2 = torch.tensor(ilfx2.reshape(x1_shape).astype(np.float32)).to(device)
        # x3 = self.classifier_3(x1 + ilfx2)

        # probs_1 = F.softmax(x1, dim=-1)
        # probs_2 = F.softmax(x2, dim=-1)

        # x = self.classifier(torch.cat((x1,x2),dim=1))

        #x1 = self.block(x1)
        # x2 = self.block_start(x2)
        # feat_1 = self.block_feat_1(x2)
        # feat_2 = self.block_feat_2(feat_1)
        # feat_3 = self.block_feat_3(feat_2)
        # feat_4 = self.block_feat_4(feat_3)
        #
        # feat_5 = self.block_feat_5(feat_4) + feat_3
        # feat_6 = self.block_feat_6(feat_5) + feat_2
        # feat_7 = self.block_feat_7(feat_6) + feat_1
        # feat_8 = self.block_feat_8(feat_7)
        # ox1 = self.block_end(feat_8)


        # ch1 = self.classifier_1(x1[:,0,:,:])
        # ch2 = self.classifier_2(x1[:,1,:,:])

        flat = self.flatten(x1)
        flat = torch.cat((flat,x2),dim=1)
        ch3 = self.classifier_3(flat)

        #
        # ranges = nn.Softmax()(ranges).reshape(-1,3)
        #
        # for k in range(ranges.shape[0]):
        #     ch1[k] = ch1[k] * ranges[k,0]
        #     ch2[k] = ch2[k] * ranges[k,1]
        #     ch3[k] = ch3[k] * ranges[k,2]
        ox1 =  ch3

        feat_1 = ch3

        return feat_1,ox1.reshape(-1,10)#x1 * 0.4 + ox2 * 0.6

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
            x1,ranges = inputs[0].to(device),inputs[1].to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            # inputs = inputs.to(device)
            outputs = model(x1,ranges,None)  # Outputs are raw logits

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
            x1,ranges = inputs[0].to(device),inputs[1].to(device)
            labels = labels.to(device)
            # inputs = inputs.to(device)
            features,outputs = model(x1,ranges,None)  # Outputs are raw logits
            _, predicted = torch.max(outputs, dim=1)  # Get class predictions

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy


from ultralytics import YOLO

# Load a model
model = YOLO("runs/classify/train37/weights/best.pt").to(device)  # load a pretrained model (recommended for training)

# Train the model

#Teacher model
nn_deep = model.model.to(device)

# del model
# del results
#Student model
#nn_light_state = torch.load("nn_light_orig_fisher_upscale.pth",map_location=torch.device('cpu'))
nn_light = LightNN(num_classes=10).to(device)
#nn_light.load_state_dict(nn_light_state)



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
            x1,ranges = inputs[0].to(device), inputs[1].to(device)
            labels =  labels.to(device)

            optimizer.zero_grad()

            # Forward pass with the teacher model - do not save gradients here as we do not change the teacher's weights
            with torch.no_grad():
                teacher_logits,teacher_features = teacher(x1)
                 

                teacher_logits = nn.functional.softmax(teacher_logits / T, dim=-1)

            # Forward pass with the student model
            student_features,student_logits = student(x1,ranges,None)

            # Compute the graph representations.
            teacher_graph = compute_graph(teacher_features)
            student_graph = compute_graph(student_features)
            
            # Graph-based distillation loss: match the student graph to the teacher graph.
            loss_graph = mse_loss_fn(student_graph, teacher_graph)

            # Soften the student logits by applying softmax first and log() second
            soft_targets = nn.functional.softmax(teacher_logits / T, dim=-1)
            soft_prob = nn.functional.log_softmax(student_logits / T, dim=-1)

            # Calculate the soft targets loss. Scaled by T**2 as suggested by the authors of the paper "Distilling the knowledge in a neural network"
            soft_targets_loss = torch.sum(soft_targets * (soft_targets - soft_prob)) / soft_prob.size()[0] * (T ** 2)

            # Calculate the true label loss
            label_loss = ce_loss(student_logits, labels)

            # Weighted sum of the two losses
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss + graph_weight * loss_graph

            loss.backward()
            #torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader)}")


# Apply ``train_knowledge_distillation`` with a temperature of 2. Arbitrarily set the weights to 0.75 for CE and 0.25 for distillation loss.
train_knowledge_distillation(teacher=nn_deep, student=nn_light, train_loader=train_loader, epochs=50,
                             learning_rate=0.0013, T=2, soft_target_loss_weight=0.25, ce_loss_weight=0.75, graph_weight=0,
                             device=device, momentum=0.91)
test_accuracy_light_ce_and_kd = test(nn_light, test_loader, device)

print("Test accuracy : " + str(test_accuracy_light_ce_and_kd))

# Save the model
torch.save(nn_light.state_dict(), "nnlight_fft.pth")
