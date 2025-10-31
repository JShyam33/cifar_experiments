# mymodel.py
import torch.nn as nn
from ultralytics.utils.loss import v8ClassificationLoss
import torch
import numpy as np

class ThermometerEncoder(nn.Module):
    def __init__(self, size=64, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = size

    def __call__(self, img_orig, *args, **kwargs):
        # Expect img_orig to be a batch of images: shape (B, 3, H, W)
        # Convert to NumPy array (assumes tensor is on CPU)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
            im = np.zeros((3, 10, H, W), dtype=np.float32)
            for c in range(3):
                im[c, :, :] = (img_np[i, c, None, :, :] <= t[c, :, None, None]).astype(np.float32)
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
        return out_tensor  #[torch.from_numpy(img_orig.numpy()), out_tensor,torch.from_numpy(ranges)]

class nn_light(nn.Module):

    def __init__(self, num_classes, sz=32, width=1.0, depth=1.0, dropout=0.0, **kwargs):
        super(nn_light, self).__init__()
        self.criterion = v8ClassificationLoss()
        self.imsize = sz
        self.width = width
        self.depth = depth
        self.dropout = dropout

        self.neurons = int(5000 * self.width)
        self.num_layers = int(2 * self.depth)
        self.dropout_linspace = torch.linspace(0.1, self.dropout, self.num_layers).tolist()


        self.block_1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.imsize * self.imsize * 1 * 10, self.neurons),
            nn.Sequential(*[
                nn.Sequential(
                    nn.Linear(self.neurons, self.neurons),
                    nn.BatchNorm1d(self.neurons),
                    nn.ReLU(),
                    nn.Dropout(self.dropout_linspace[n])
                ) for n in range(self.num_layers)
            ]),
            nn.Linear(self.neurons, num_classes),
        )

        self.block_2 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.imsize * self.imsize * 1 * 10, self.neurons),
            nn.Sequential(*[
                nn.Sequential(
                    nn.Linear(self.neurons, self.neurons),
                    nn.BatchNorm1d(self.neurons),
                    nn.ReLU(),
                    nn.Dropout(self.dropout_linspace[n])
                ) for n in range(self.num_layers)
            ]),
            nn.Linear(self.neurons, num_classes),
        )

        self.block_3 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.imsize * self.imsize * 1 * 10, self.neurons),
            nn.Sequential(*[
                nn.Sequential(
                    nn.Linear(self.neurons, self.neurons),
                    nn.BatchNorm1d(self.neurons),
                    nn.ReLU(),
                    nn.Dropout(self.dropout_linspace[n])
                ) for n in range(self.num_layers)
            ]),
            nn.Linear(self.neurons, num_classes),
        )

        # self.block_start = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(4096 , 8600),
        #     nn.BatchNorm1d(8600),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        # )
        #
        # self.block_end = nn.Sequential(
        #     nn.Linear(8600, 4300),
        #     nn.BatchNorm1d(4300),
        #     nn.ReLU(),
        #
        #     nn.Dropout(0.3),
        #     nn.Linear(4300, num_classes),
        # )

        self.thermometer = ThermometerEncoder(64)
        #self.fv_vector = FVEncoder(n_components=16)
        #self.fv_vector.train_gmm(all_descriptors)

        self.init_coeff = 1
        #self._initialize_weights()

    def forward(self, batch, *args, **kwargs):
        inp = batch["img"] if isinstance(batch, dict) else batch
        dtype = inp.dtype
        inp = (inp * 255).to(torch.uint8)
        inp = self.thermometer(inp).to(dtype)
        x = self.block_1(inp[:, 0, :, :, :])
        x1 = self.block_2(inp[:, 1, :, :, :])
        x2 = self.block_3(inp[:, 2, :, :, :])
        ox1 = torch.mean(torch.stack([x, x1, x2]), dim=0)
        x = nn.functional.softmax(ox1, dim=-1)

        return self.criterion(x, batch) if isinstance(batch, dict) else x

    # def _initialize_weights(self):
    #     #Initialize convolutional and linear layers using Xavier initialization.
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv2d):
    #             nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
    #             if m.bias is not None:
    #                 nn.init.zeros_(m.bias)
    #         elif isinstance(m, nn.Linear):
    #             nn.init.xavier_uniform_(m.weight, gain=self.init_coeff)
    #             if m.bias is not None:
    #                 nn.init.zeros_(m.bias)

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