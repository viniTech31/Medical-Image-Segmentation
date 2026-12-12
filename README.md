
Multimodal Medical Image Segmentation Dashboard

Project Overview
A deep learning-based medical image segmentation project that uses a U-Net model to identify brain tumor regions from multimodal MRI scans.

Technologies Used
- Python
- PyTorch
- NumPy
- Matplotlib
- Streamlit
- Nibabel

Main Features
- Multimodal MRI image preprocessing
- U-Net based brain tumor segmentation
- Tumor prediction and visualization
- Dice score evaluation
- Uncertainty visualization
- Interactive Streamlit dashboard

How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Evaluate the model:

```bash
python evaluate.py
```

Run the dashboard:

```bash
streamlit run app.py
```
