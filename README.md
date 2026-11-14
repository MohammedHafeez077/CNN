# VisionDigits — CNN Handwritten Digit Recognition

A complete Convolutional Neural Network (CNN) project with a Streamlit UI. Upload an image of one handwritten digit (0–9), and the CNN predicts the digit and displays class confidence.

## Files
- `app.py` — Streamlit interface and image prediction
- `train.py` — CNN training and evaluation script
- `data/digits_dataset.csv` — included 1,797-row, 64-pixel-feature dataset
- `data/digits_images.npz` — compact image/label array archive
- `models/digit_cnn.pth` — trained PyTorch CNN weights and metrics
- `models/metrics.json` — held-out test metrics
- `requirements.txt` — dependencies

## Dataset note
This project uses the built-in scikit-learn Digits dataset: 1,797 grayscale 8×8 images of handwritten digits from 0 to 9. It is included locally, so no dataset download is required. It is a small educational dataset, not production-grade image data.

## Setup (Windows)
Use Python 3.10–3.12 recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Streamlit
```powershell
python -m streamlit run app.py
```
Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Retrain
```powershell
python train.py
```
This reads the included CSV, trains the CNN, and overwrites the model and metrics files.

## Model overview
- Input: one grayscale image, 8×8 pixels, normalized to [0, 1]
- Conv2D: 1 input channel → 16 feature maps, 3×3 kernel, ReLU
- Max pooling: 2×2
- Conv2D: 16 → 32 feature maps, 3×3 kernel, ReLU
- Max pooling: 2×2
- Fully connected layer: 64 units, ReLU
- Dropout: 0.25
- Output: 10 logits, one per digit; softmax is applied to display probabilities

## Troubleshooting
- `ModuleNotFoundError`: activate `.venv` and run `pip install -r requirements.txt`.
- Missing model: run `python train.py` from the project root.
- Streamlit not found: use `python -m streamlit run app.py`.
- Upload predictions look poor: use one centered, high-contrast digit. The model was trained on tiny 8×8 images, so complex photos may not work well.
- If PyTorch installation fails, install the CPU build appropriate for your operating system from the official PyTorch installation selector, then install the remaining requirements.

## Viva summary
"This project recognizes handwritten digits from 0 to 9 using a Convolutional Neural Network. The CNN learns local image features through convolution and pooling layers. The trained network is saved as a PyTorch state dictionary. The Streamlit application loads those weights, preprocesses an uploaded image to the model's 8×8 input format, and displays the predicted digit and confidence scores."
