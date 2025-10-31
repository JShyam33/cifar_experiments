import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models

# Check if GPU is available, and if not, use the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

# Below we are preprocessing data for CIFAR-10. We use an arbitrary batch size of 128.
transforms_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Resize((224, 224))
])

# Loading the CIFAR-10 dataset:
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms_cifar)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms_cifar)

#Dataloaders
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

import torch.nn as nn

# Deeper neural network class to be used as teacher:
class DeepNN(nn.Module):
    def __init__(self, num_classes=10):
        super(DeepNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x



class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(224 * 224 * 3, 32768),
            nn.ReLU(),
            nn.Linear(32768,16384),
            nn.ReLU(),
            nn.Linear(16384,8192),
            nn.ReLU(),
            nn.Linear(8192,4096),
            nn.ReLU(),
            nn.Linear(4096,2048),
            nn.ReLU(),
            nn.Linear(2048,1024),
            nn.ReLU(),
            nn.Linear(1024, num_classes)  # Output layer with num_classes
        )

    def forward(self, x):
        x = self.classifier(x)
        return x



class ShallowMLP(nn.Module):
    def __init__(self, num_classes):
        super(ShallowMLP, self).__init__()
        self.fc1 = nn.Linear(32 * 32 * 3, 5120)
        self.fc2 = nn.Linear(5120, 5120)
        self.fc3 = nn.Linear(5120, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)  # Add dropout with a 50% drop rate

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)  # Apply dropout after the first layer
        x = self.relu(self.fc2(x))
        x = self.dropout(x)  # Apply dropout after the second layer
        x = self.fc3(x)
        return x

#resnet = torch.load("/content/resnet50_cifar10_lr01.pth",map_location=device)
#densenet = torch.load("/content/densenet169_cifar10_lr01.pth",map_location=device)

def train(model, train_loader, epochs, learning_rate, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            # inputs: A collection of batch_size images
            # labels: A vector of dimensionality batch_size with integers denoting class of each image
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            # outputs: Output of the network for the collection of images. A tensor of dimensionality batch_size x num_classes
            # labels: The actual labels of the images. Vector of dimensionality batch_size
            loss = criterion(outputs, labels)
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
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy

def train_knowledge_distillation_v2(teacher, student, train_loader, epochs, learning_rate, T,
                                    soft_target_loss_weight, ce_loss_weight,
                                    hint_loss_weight, device):
    """
    Extended function for training the student model with knowledge distillation and L2 regularization.
    """
    # Loss functions
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    kl_div_loss = nn.KLDivLoss(reduction='batchmean')

    # Optimizer with L2 regularization (weight decay)
    optimizer = optim.Adam(student.parameters(), lr=learning_rate, weight_decay=1e-4)

    # Ensure teacher is in evaluation mode and student in training mode
    teacher.eval()
    student.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # Teacher forward pass
            with torch.no_grad():
                teacher_logits = teacher(inputs)
                #teacher_features = teacher.fc2  # Intermediate feature extraction
                teacher_logits = nn.functional.softmax(teacher_logits / T, dim=-1)

            # Student forward pass
            student_logits = student(inputs)
            #student_features = student.fc2  # Intermediate feature extraction

            # Loss components
            # 1. Soft target loss (KL divergence)
            soft_prob = nn.functional.log_softmax(student_logits / T, dim=-1)
            soft_target_loss = kl_div_loss(soft_prob, teacher_logits) * (T ** 2)

            # 2. Hard target loss (CE loss)
            label_loss = ce_loss(student_logits, labels)

            # 3. Hint-based distillation loss (MSE on intermediate features)
            #hint_loss = mse_loss(student_features, teacher_features.detach())

            # Weighted total loss
            loss = (soft_target_loss_weight * soft_target_loss +
                    ce_loss_weight * label_loss
                    )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}")


vit = torch.load("vit_b16.torch")

torch.manual_seed(42)
nn_deep = models.vit_b_16(num_classes=10).to(device)
vit['encoder.pos_embedding'] = vit['encoder.pos_embedding'].permute(1, 0, 2)
nn_deep.load_state_dict(vit,strict=False)
nn_deep.to(device)
train(nn_deep, train_loader, epochs=10, learning_rate=0.001, device=device)
test_accuracy_deep = test(nn_deep, test_loader, device)

torch.manual_seed(42)
nn_light = LightNN(num_classes=10).to(device)

torch.manual_seed(42)
new_nn_light = LightNN(num_classes=10).to(device)


train(nn_light, train_loader, epochs=10, learning_rate=0.001, device=device)
test_accuracy_light_ce = test(nn_light, test_loader, device)

print(f"Teacher accuracy: {test_accuracy_deep:.2f}%")
print(f"Student accuracy: {test_accuracy_light_ce:.2f}%")

"""#Knowledge distillation

# Training with updated function
train_knowledge_distillation_v2(
    teacher=nn_deep,
    student=new_nn_light,
    train_loader=train_loader,
    epochs=20,
    learning_rate=0.0013,
    T=2,
    soft_target_loss_weight=0.1,
    ce_loss_weight=0.9,
    hint_loss_weight=0.5,  # Balance the importance of hint loss
    device=device
)

test_accuracy_light_ce = test(new_nn_light, test_loader, device)
"""
def train_knowledge_distillation(teacher, student, train_loader, epochs, learning_rate, T, soft_target_loss_weight, ce_loss_weight, device,momentum):
    ce_loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(student.parameters(), lr=learning_rate)

    teacher.eval()  # Teacher set to evaluation mode
    student.train() # Student to train mode

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward pass with the teacher model - do not save gradients here as we do not change the teacher's weights
            with torch.no_grad():
                teacher_logits = teacher(inputs)
                teacher_logits = nn.functional.softmax(teacher_logits / T, dim=-1)

            # Forward pass with the student model
            student_logits = student(inputs)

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

# Apply ``train_knowledge_distillation`` with a temperature of 2. Arbitrarily set the weights to 0.75 for CE and 0.25 for distillation loss.
train_knowledge_distillation(teacher=nn_deep, student=new_nn_light, train_loader=train_loader, epochs=20, learning_rate=0.0013, T=2, soft_target_loss_weight=0.25, ce_loss_weight=0.75, device=device,momentum=0.68)
test_accuracy_light_ce_and_kd = test(new_nn_light, test_loader, device)

# Compare the student test accuracy with and without the teacher, after distillation
print(f"Teacher accuracy: {test_accuracy_deep:.2f}%")
print(f"Student accuracy without teacher: {test_accuracy_light_ce:.2f}%")
print(f"Student accuracy with CE + KD: {test_accuracy_light_ce_and_kd:.2f}%")

model = torch.save(new_nn_light.state_dict(), "new_nn_light.pth")
