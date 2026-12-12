import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
from model import UNet

# Page configuration
st.set_page_config(
    page_title="Medical Image Segmentation",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Multimodal Medical Image Segmentation Dashboard")

st.write(
    "Brain MRI segmentation with Monte Carlo Dropout "
    "and uncertainty visualization."
)

device = torch.device("cpu")


# Load trained model
@st.cache_resource
def load_model():

    model = UNet().to(device)

    model.load_state_dict(
        torch.load(
            "models/unet_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    return model


# Load test dataset
@st.cache_data
def load_data():

    data = np.load(
        "outputs/preprocessed/test_data.npz"
    )

    return data["images"], data["masks"]


# Monte Carlo Dropout
def generate_prediction(image, passes=10):

    model = load_model()

    tensor = torch.tensor(
        image,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    model.eval()

    # Enable dropout during inference
    for layer in model.modules():

        if isinstance(layer, torch.nn.Dropout2d):
            layer.train()

    predictions = []

    with torch.no_grad():

        for _ in range(passes):

            output = model(tensor)

            probability = torch.sigmoid(output)

            predictions.append(
                probability.cpu().numpy()[0, 0]
            )

    predictions = np.array(predictions)

    mean_prediction = np.mean(
        predictions, axis=0
    )

    uncertainty = np.var(
        predictions, axis=0
    )

    # Normalize uncertainty for visualization
    maximum = uncertainty.max()

    if maximum > 0:
        uncertainty = uncertainty / maximum

    return mean_prediction, uncertainty


# Load data
try:

    images, masks = load_data()
    model = load_model()

except Exception as error:

    st.error(f"Error loading project files: {error}")
    st.stop()


# Sidebar controls
st.sidebar.header("Dashboard Controls")

slice_number = st.sidebar.slider(
    "Select MRI Slice",
    0,
    len(images) - 1,
    50
)

modality = st.sidebar.selectbox(
    "Select MRI Modality",
    ["T1n", "T1c", "T2w", "T2f"]
)

modality_index = {
    "T1n": 0,
    "T1c": 1,
    "T2w": 2,
    "T2f": 3
}

prediction_threshold = st.sidebar.slider(
    "Segmentation Threshold",
    0.0,
    1.0,
    0.5,
    0.05
)

uncertainty_threshold = st.sidebar.slider(
    "Uncertainty Threshold",
    0.0,
    1.0,
    0.3,
    0.05
)


# Generate prediction
image = images[slice_number]

with st.spinner("Generating predictions using 10 passes..."):

    prediction, uncertainty = generate_prediction(
        image,
        passes=10
    )


# Create masks
predicted_mask = (
    prediction >= prediction_threshold
).astype(np.uint8)

ground_truth = masks[slice_number]


st.write(
    "Ground Truth Tumor Pixels:",
    int(ground_truth.sum())
)
low_confidence = (
    uncertainty >= uncertainty_threshold
)


# Display selected slice
st.subheader(f"MRI Slice: {slice_number}")

col1, col2 = st.columns(2)

with col1:

    st.image(
        image[modality_index[modality]],
        caption=f"Original MRI - {modality}",
        use_container_width=True
    )

with col2:

    fig, ax = plt.subplots()

    heat = ax.imshow(
        prediction,
        cmap="inferno",
        vmin=0,
        vmax=max(float(prediction.max()), 0.001)
    )

    ax.set_title("Tumor Prediction Probability")

    fig.colorbar(heat, ax=ax)

    st.pyplot(fig)

    plt.close(fig)
st.subheader("Binary Segmentation Mask")

st.image(
    predicted_mask * 255,
    caption="Predicted Tumor Regions",
    clamp=True,
    use_container_width=True
)


# Ground truth and uncertainty
st.subheader("Segmentation and Uncertainty Analysis")

col3, col4 = st.columns(2)

with col3:

    st.image(
        ground_truth,
        caption="Ground Truth Mask",
        use_container_width=True
    )

with col4:

    fig, ax = plt.subplots()

    heatmap = ax.imshow(
        uncertainty,
        cmap="hot",
        vmin=0,
        vmax=1
    )

    ax.set_title("Epistemic Uncertainty Heatmap")

    fig.colorbar(heatmap, ax=ax)

    st.pyplot(fig)

    plt.close(fig)


# Low-confidence region highlighting
st.subheader("Low-Confidence Region Highlighting")

fig, ax = plt.subplots()

ax.imshow(
    image[modality_index[modality]],
    cmap="gray"
)

overlay = np.ma.masked_where(
    ~low_confidence,
    low_confidence
)

ax.imshow(
    overlay,
    cmap="autumn",
    alpha=0.6
)

ax.set_title("Highlighted Uncertain Regions")

st.pyplot(fig)

plt.close(fig)


# Statistics
st.subheader("Segmentation Statistics")

col5, col6, col7 = st.columns(3)

col5.metric(
    "Predicted Tumor Pixels",
    int(predicted_mask.sum())
)

col6.metric(
    "Uncertain Pixels",
    int(low_confidence.sum())
)

col7.metric(
    "Forward Passes",
    10
)

st.info(
    "This is an educational research prototype. "
    "Its predictions and uncertainty maps are not "
    "clinically validated and must not be used for diagnosis."
)

st.success("Dashboard loaded successfully!")