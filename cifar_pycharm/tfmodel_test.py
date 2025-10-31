import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
batch_size = 64
image_size = 32
patch_size = 4
embed_dim = 128
num_heads = 4
mlp_dim = 1024
num_layers = 15
num_classes = 10
epochs = 100
lr = 1e-3
weight_decay = 1e-4
patience = 7

# Data augmentation & normalization
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
    transforms.ColorJitter(contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# CIFAR-10 datasets
train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                             transform=transform_train)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                            transform=transform_test)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, embed_dim=64, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(in_channels * patch_size * patch_size, embed_dim)

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        p = self.patch_size
        # Extract patches: shape [B, C, H/p, W/p, p, p]
        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.contiguous().view(B, C, -1, p, p)
        # Rearrange to [B, num_patches, C, p, p]
        patches = patches.permute(0, 2, 1, 3, 4)
        # Flatten to [B, num_patches, C*p*p]
        patches = patches.contiguous().view(B, -1, C * p * p)
        # Linear projection to embed_dim
        embeddings = self.proj(patches)
        return embeddings

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, N, E]
        y = self.norm1(x)
        attn_out, _ = self.attn(y, y, y)
        x = x + attn_out
        y = self.norm2(x)
        x = x + self.mlp(y)
        return x

class ViT(nn.Module):
    def __init__(self, image_size, patch_size, embed_dim, num_layers, num_heads, mlp_dim, num_classes, dropout=0.1):
        super().__init__()
        self.patch_embed_1 = PatchEmbedding(3, embed_dim, patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.pos_emb_1 = nn.Parameter(torch.randn(1, num_patches, embed_dim))
        self.blocks_1 = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm_1 = nn.LayerNorm(embed_dim)


        self.fc = nn.Linear(embed_dim, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.patch_embed_1(x)
        x = x + self.pos_emb_1
        for blk in self.blocks_1:
            x = blk(x)
        x = self.norm_1(x)

        x = x.mean(dim=1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# # Instantiate model, optimizer, scheduler, loss
# model = ViT(image_size, patch_size, embed_dim, num_layers, num_heads, mlp_dim, num_classes).to(device)
# optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
# scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
criterion = nn.CrossEntropyLoss()
# #
# # Training loop with early stopping
# best_loss = np.inf
# patience_counter = 0
# for epoch in range(epochs):
#     model.train()
#     train_loss = 0
#     correct = 0
#     total = 0
#     for images, labels in train_loader:
#         images, labels = images.to(device), labels.to(device)
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item() * images.size(0)
#         _, preds = outputs.max(1)
#         correct += preds.eq(labels).sum().item()
#         total += labels.size(0)
#     train_loss /= total
#     train_acc = correct / total
#
#     model.eval()
#     val_loss = 0
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for images, labels in test_loader:
#             images, labels = images.to(device), labels.to(device)
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#             val_loss += loss.item() * images.size(0)
#             _, preds = outputs.max(1)
#             correct += preds.eq(labels).sum().item()
#             total += labels.size(0)
#     val_loss /= total
#     val_acc = correct / total
#
#     print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
#
#     scheduler.step()
#
#     # Early stopping
#     if val_loss < best_loss:
#         best_loss = val_loss
#         torch.save(model, 'best_vit.pth')
#         patience_counter = 0
#     else:
#         patience_counter += 1
#         if patience_counter >= patience:
#             print("Early stopping triggered.")
#             break

# Load best and evaluate
#model = ViT(image_size, patch_size, embed_dim, num_layers, num_heads, mlp_dim, num_classes).to(device)
model = torch.load('thebest_vit_0_7507.pth',weights_only=False)

#model.load_state_dict(torch.load('thebest_vit_0_7507.pth', map_location=device))
torch.save(model.state_dict(),"thebest_vit_weights.pth")
model.eval()

test_loss = 0
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

test_loss /= total
test_acc = correct / total
print(f"Test accuracy: {test_acc:.4f}")
