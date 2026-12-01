# Artimis Bird Classifier
### 20-Class Indian Bird Species Classification using CNNs, Transfer Learning & Fine-Tuning

## Project Overview
An end-to-end Deep Learning and Computer Vision project in PyTorch for classifying **20 Indian bird species** across **18,055 RGB images** (`224 x 224`). Using a stratified 80/10/10 split (14,444 train / 1,805 validation / 1,806 test), inverse-frequency class weights, training-only data augmentation, `ReduceLROnPlateau` scheduling, and Early Stopping (`MAX_EPOCHS=250`), the project compares a custom CNN trained from scratch against frozen and two-stage fine-tuned pretrained architectures, complete with error analysis, CLI inference (`predict.py`), and a Streamlit demo (`app.py`).

## Model Structures

1. **Custom CNN (`CustomCNN`, from scratch)**
   - **Feature Extractor (`self.features`):** 4 sequential double-convolution blocks (`3 -> 32 -> 64 -> 128 -> 256`), each containing two `3x3` convolutions (`bias=False`), `BatchNorm2d`, `ReLU`, and `MaxPool2d(2, 2)`, plus spatial regularization (`Dropout2d(0.10)` and `Dropout2d(0.15)`) in Blocks 3 and 4.
   - **Pooling & Classifier (`self.avgpool` + `self.classifier`):** `AdaptiveAvgPool2d((1, 1))` followed by `Dropout(0.4) -> Linear(256, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 20)` with Kaiming/Xavier weight initialization.

2. **ResNet-18 — Frozen Transfer Learning**
   - **Backbone:** ImageNet-pretrained `ResNet-18` with all convolutional layers frozen (`requires_grad=False`).
   - **Classifier Head:** Replaced `fc` with `Dropout(0.3) -> Linear(512, 20)` (`10,260` trainable parameters).

3. **ResNet-18 — Two-Stage Fine-Tuning**
   - **Stage 1:** Uses the best checkpoint from frozen Transfer Learning (`models/best_resnet18_tl.pth`).
   - **Stage 2:** Keeps `conv1`–`layer2` frozen and unfreezes `layer3`, `layer4`, and `fc` with differential learning rates (`5e-5`, `1e-4`, `5e-4`; `10,503,700` trainable parameters).

4. **EfficientNet-B0 — Two-Stage Transfer Learning & Fine-Tuning**
   - **Stage 1:** ImageNet-pretrained `EfficientNet-B0` with `features` frozen and a new `Dropout(0.3) -> Linear(1280, 20)` classifier head.
   - **Stage 2:** Unfreezes upper MBConv blocks (`features[5:]`) and `classifier` with differential learning rates (`1e-4`, `5e-4`; `3,724,508` trainable parameters).

## Model Accuracy & Performance (Held-Out Test Set: 1,806 Images)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Parameters (Total / Trainable) | Model Size | Training Time | Inference Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Custom CNN (`CustomCNN`)** | 91.58% | 90.34% | 91.56% | 1,244,148 / 1,244,148 | **4.77 MB** | 5,239.4 s | 0.617 ms/img |
| **ResNet-18 (Frozen TL)** | 83.28% | 80.60% | 83.21% | 11,186,772 / 10,260 | 42.75 MB | **1,751.5 s** | **0.325 ms/img** |
| **ResNet-18 (Two-Stage FT)** | 94.30% | 93.08% | 94.23% | 11,186,772 / 10,503,700 | 42.75 MB | 3,848.6 s | 0.344 ms/img |
| **EfficientNet-B0 (TL + FT)** | **95.07%** | **94.03%** | **95.03%** | 4,033,168 / 3,724,508 | 15.68 MB | 4,016.8 s | 0.530 ms/img |

**Best Test Accuracy:** **95.07%** — `EfficientNet-B0 (Two-Stage TL + FT)` (Macro Precision: `94.15%`, Macro Recall: `94.04%`)

## Dataset & Tech Stack
- **Dataset:** 20 Indian bird species, 18,055 RGB images (`224 x 224`), stratified split (`SEED=42`): Train `14,444` / Val `1,805` / Test `1,806`
- **Tech Stack:** Python · PyTorch · Torchvision · CUDA (RTX 5050 Laptop GPU) · NumPy · Pandas · Scikit-learn · Matplotlib · Seaborn · Streamlit
