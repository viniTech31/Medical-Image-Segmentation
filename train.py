import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from model import UNet

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device
device = torch.device("cpu")

# Load both training patients
patient_14 = np.load("outputs/preprocessed/patient_00014.npz")
patient_19 = np.load("outputs/preprocessed/patient_00019.npz")

# Combine training images
X_train = np.concatenate(
    [patient_14["images"], patient_19["images"]],
    axis=0
)

Y_train = np.concatenate(
    [patient_14["masks"], patient_19["masks"]],
    axis=0
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32).unsqueeze(1)

# Create dataset
train_dataset = TensorDataset(X_train, Y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)


# Dice + BCE Loss
class DiceBCELoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([5.0])
        )

    def forward(self, predictions, targets):

        bce_loss = self.bce(predictions, targets)

        probabilities = torch.sigmoid(predictions)

        intersection = (
            probabilities * targets
        ).sum(dim=(1, 2, 3))

        denominator = (
            probabilities.sum(dim=(1, 2, 3)) +
            targets.sum(dim=(1, 2, 3))
        )

        dice_loss = 1 - (
            (2 * intersection + 1e-7) /
            (denominator + 1e-7)
        )

        return bce_loss + dice_loss.mean()


# Initialize model
model = UNet().to(device)

criterion = DiceBCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0005
)

# Training settings
epochs = 25

Path("models").mkdir(exist_ok=True)

print("\n========== U-NET TRAINING ==========")
print("Training patients: 00014 and 00019")
print("Independent test patient: 00031")
print("Total training samples:", len(train_dataset))


# Training loop
for epoch in range(epochs):

    model.train()
    total_loss = 0

    for images, masks in train_loader:

        images = images.to(device)
        masks = masks.to(device)

        # Horizontal flip augmentation
        if torch.rand(1).item() > 0.5:

            images = torch.flip(images, dims=[3])
            masks = torch.flip(masks, dims=[3])

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {average_loss:.4f}"
    )


# Save final model
torch.save(
    model.state_dict(),
    "models/unet_model.pth"
)

print("\n========== TRAINING COMPLETED ==========")
print("Total training samples:", len(train_dataset))
print("Model saved: models/unet_model.pth")