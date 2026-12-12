import torch
import numpy as np
import matplotlib.pyplot as plt
from model import UNet

# Device
device = torch.device("cpu")

# Load trained model
model = UNet().to(device)

model.load_state_dict(
    torch.load(
        "models/unet_model.pth",
        map_location=device,
        weights_only=True
    )
)


def enable_dropout(model):
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout2d):
            layer.train()


def generate_uncertainty(image, passes=10):

    image = torch.tensor(
        image,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    model.eval()
    enable_dropout(model)

    predictions = []

    with torch.no_grad():

        for _ in range(passes):

            output = model(image)

            probability = torch.sigmoid(output)

            predictions.append(
                probability.cpu().numpy()[0, 0]
            )

    predictions = np.array(predictions)

    mean_prediction = np.mean(predictions, axis=0)

    uncertainty = np.var(predictions, axis=0)

    return mean_prediction, uncertainty


if __name__ == "__main__":

    data = np.load(
        "outputs/preprocessed/test_data.npz"
    )

    image = data["images"][50]

    prediction, uncertainty = generate_uncertainty(
        image, passes=10
    )

    # Display results
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image[1], cmap="gray")
    plt.title("Original MRI")

    plt.subplot(1, 3, 2)
    plt.imshow(prediction, cmap="gray")
    plt.title("Predicted Tumor")

    plt.subplot(1, 3, 3)
    plt.imshow(uncertainty, cmap="hot")
    plt.title("Uncertainty Heatmap")

    plt.tight_layout()
    plt.show()

    print("Monte Carlo Dropout completed!")
    print("Forward passes: 10")
    print("Uncertainty map generated!")