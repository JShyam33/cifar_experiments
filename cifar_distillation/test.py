import torch.nn as nn
import torch
import numpy as np
from ultralytics.utils.loss import v8ClassificationLoss
from ultralytics import YOLO
from ultralytics.models.yolo.classify import ClassificationTrainer
from ultralytics.utils import DEFAULT_CFG
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import cv2
from copy import deepcopy
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
import os 
import random
from copy import copy
from pathlib import Path
import pyarrow

import ray.train
from ray.tune import Callback
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.bayesopt import BayesOptSearch
from ray import  tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune import stopper
from ray import train, tune
from mymodel import nn_light
import yaml
def np_float_representer(dumper, value):
    return dumper.represent_float(float(value))

yaml.add_representer(np.float64, np_float_representer)

# transform = transforms.Compose([
#     #transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
#     transforms.ToTensor(),  # Convert to a PyTorch tensor
#     transforms.Resize((32, 32),interpolation=transforms.InterpolationMode.BILINEAR),  # Resize to 32x32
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

class FVEncoder(torch.nn.Module):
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

    def __call__(self, img):
        """
        Compute the Fisher Vector of the input image.

        Args:
            img (Tensor): Input grayscale image (1 channel, shape [1, H, W]).
            label: Corresponding label (unchanged).

        Returns:
            fv (Tensor): Fisher Vector of the image.
            label: Unchanged label.
        """
        # Convert to numpy array without squeezing the channel dimension
        img_np = img.cpu().numpy().astype(np.uint8)  # Expected shape: [B, 1, H, W]
        B, C, H, W = img_np.shape

        # Prepare output array (make sure to use the correct variable name, e.g., out_np)
        out_np = np.zeros((B, 4096), dtype=np.float32)

        for i in range(B):
            # Extract the 2D image by removing the channel dimension
            img_i = img_np[i, 0, :, :]

            # Compute dense SIFT features
            sift = cv2.SIFT_create()
            kp = [cv2.KeyPoint(x, y, 8) for y in range(0, H, 8) for x in range(0, W, 8)]
            _, descriptors = sift.compute(img_i, kp)

            if descriptors is None or len(descriptors) == 0:
                raise ValueError("No descriptors could be extracted from the image.")

            # Compute Fisher Vector
            fv = self.fisher_vector_encoding(descriptors)
            out_np[i] = fv

        # Convert Fisher Vector to a tensor (ensure 'device' is defined)
        fv_tensor = torch.from_numpy(out_np).to(img.dtype).to(device)
        return fv_tensor


class CustomTrainer(ClassificationTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.loss_type = "CWDLoss"

    def get_model(self, cfg=None, weights=None, verbose=True,**kwargs):
        config = kwargs["config"]
        width = config["width"] if isinstance(config["width"], float) else float(config["width"].sample())
        depth = config["depth"] if isinstance(config["depth"], float) else float(config["depth"].sample())
        dropout = config["dropout"] if isinstance(config["dropout"], float) else float(config["dropout"].sample())
        light = nn_light(10, sz=32, width=width, depth=depth, dropout=dropout)
        return light




# sz 128 : /home/sjoshi/NewQuantYolo/runs/classify/train166/weights/best.pt
# sz 64 : /home/sjoshi/NewQuantYolo/runs/classify/train177/weights/best.pt
# sz 32 : /home/sjoshi/NewQuantYolo/runs/classify/train175/weights/best.pt

def train_fn(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_model = YOLO("/home/sjoshi/NewQuantYolo/runs/classify/train175/weights/best.pt", task="classify")
    #yolo_model.train(data="cifar10", epochs=10, batch=128, imgsz=64, workers=8, momentum=0.9)
    model = YOLO("yolo11n-cls.pt", task="classify").to(
        device)

    width = config["width"] if isinstance(config["width"],float) else float(config["width"].sample())
    depth = config["depth"] if isinstance(config["depth"],float) else float(config["depth"].sample())
    dropout = config["dropout"] if isinstance(config["dropout"],float) else float(config["dropout"].sample())
    initial_lr = config["lr0"] if isinstance(config["lr0"],float) else float(config["lr0"].sample())
    momentum = config["momentum"] if isinstance(config["momentum"],float) else float(config["momentum"].sample())
    weight_decay = config["weight_decay"] if isinstance(config["weight_decay"],float) else float(config["weight_decay"].sample())

    light = nn_light(10, sz=32, width=width, depth=depth, dropout=dropout)
    light.yaml = {"name": "nn_light", "nc": 10}
    model.model = light

    model.train(trainer=CustomTrainer, teacher=yolo_model.model, data="cifar10", epochs=50, batch=128, imgsz=32, workers=8,
                momentum=momentum,lr0=initial_lr,weight_decay=weight_decay,config=config)


ray.init(address="auto")



# Define hyperparameter search space
search_space = {
    "width": tune.uniform(0.1,1),
    "depth": tune.uniform(0.1,1),
    "dropout":tune.uniform(0.1,0.9),
    "lr0": tune.loguniform(0.01, 0.05),
    "momentum": tune.uniform(0.8, 1),
    "weight_decay": tune.loguniform(5e-5, 4e-4),
}

algo = BayesOptSearch(metric="metrics/accuracy_top1", mode="max",points_to_evaluate=[{"lr0":0.01578,"momentum":0.93099,"batch":128},{"lr0":0.011,"momentum":0.95638,"batch":128}])
algo = ConcurrencyLimiter(algo, max_concurrent=4)

# Configure the ASHA scheduler for efficient pruning
asha_scheduler = ASHAScheduler(
    metric="metrics/accuracy_top1",
    mode="max",
    grace_period=10,
    reduction_factor=5,
    time_attr="epoch",
    max_t=500
)

stopper = stopper.TrialPlateauStopper(metric="metrics/accuracy_top1", mode="max", grace_period=7,std=0.02,num_results=5)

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
        num_samples=50,
        search_alg=algo,
        scheduler=asha_scheduler,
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


