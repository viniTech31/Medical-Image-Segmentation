import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from model import UNet

# Device
device = torch.device("cpu")

# Load independent test patient
data = np.load("outputs/preprocessed/patient_00031.npz")

X_test = torch.tensor(
    data["images"], dtype=torch.float32
)

Y_test = torch.tensor(
    data["masks"], dtype=torch.float32
).unsqueeze(1)

dataset = TensorDataset(X_test, Y_test)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False
)

# Load trained model
model = UNet().to(device)

model.load_state_dict(
    torch.load(
        "models/unet_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

dice_scores = []
positive_dice = []

all_predictions = []
all_probabilities = []

print("\n========== MODEL OUTPUT DIAGNOSTICS ==========")

with torch.no_grad():

    for batch_number, (images, masks) in enumerate(loader):

        images = images.to(device)
        masks = masks.to(device)

        # Model prediction
        outputs = model(images)

        if batch_number == 0:

            print("\nRAW MODEL OUTPUT")
            print("Minimum:", outputs.min().item())
            print("Maximum:", outputs.max().item())
            print("Mean:", outputs.mean().item())

        # Convert logits into probabilities
        probabilities = torch.sigmoid(outputs)

        if batch_number == 0:

            print("\nPREDICTION PROBABILITIES")
            print("Minimum:", probabilities.min().item())
            print("Maximum:", probabilities.max().item())
            print("Mean:", probabilities.mean().item())

        # Binary segmentation
        predictions = (probabilities > 0.5).float()

        # Calculate Dice for every slice
        for i in range(len(images)):

            pred = predictions[i]
            actual = masks[i]

            intersection = (pred * actual).sum()
            denominator = pred.sum() + actual.sum()

            dice = (
                (2 * intersection + 1e-7) /
                (denominator + 1e-7)
            )

            score = dice.item()
            dice_scores.append(score)

            # Tumor-positive slices only
            if actual.sum().item() > 0:
                positive_dice.append(score)

        all_predictions.append(predictions.cpu().numpy())
        all_probabilities.append(probabilities.cpu().numpy())


# Combine results
all_predictions = np.concatenate(all_predictions, axis=0)
all_probabilities = np.concatenate(all_probabilities, axis=0)

# Calculate metrics
mean_dice = np.mean(dice_scores)

tumor_dice = (
    np.mean(positive_dice) if positive_dice else 0.0
)

predicted_pixels = int(all_predictions.sum())
actual_pixels = int(Y_test.sum().item())

predicted_slices = int(
    (all_predictions.sum(axis=(1, 2, 3)) > 0).sum()
)

print("\n========== EVALUATION RESULTS ==========")

print("Test patient: 00031")
print("Total test samples:", len(dice_scores))
print("Mean Dice (all slices):", round(mean_dice, 4))
print("Mean Dice (tumor-positive slices):", round(tumor_dice, 4))
print("Actual tumor pixels:", actual_pixels)
print("Predicted tumor pixels:", predicted_pixels)
print("Slices with predicted tumors:", predicted_slices)

# Save results
Path("outputs").mkdir(exist_ok=True)

np.save("outputs/test_predictions.npy", all_predictions)
np.save("outputs/test_probabilities.npy", all_probabilities)

print("\nPredictions saved:")
print("outputs/test_predictions.npy")
print("outputs/test_probabilities.npy")

print("\nEvaluation completed!")