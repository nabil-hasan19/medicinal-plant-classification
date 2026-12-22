# medicinal-plant-classification
Medicinal plant image classification using 6 CNN models and Vision Transformer (ViT)
# Medicinal Plant Classification using Deep Learning & Vision Transformer (ViT)

This project classifies **10 species of medicinal plants** using transfer learning and fine-tuning across **6 CNN architectures** (TensorFlow/Keras) and a **Vision Transformer (ViT)** model (PyTorch & Hugging Face Transformers). The notebook runs on a **Tesla T4 GPU** in Kaggle and compares **Frozen (feature extraction)** vs. **Fine-Tuned** performance on **Dataset-2 (`Medicinal Plant-Bijly-withBG`)**.

---

## Best Model Highlight

- **Best Architecture:** Fine-Tuned Vision Transformer (`google/vit-base-patch16-224`)
- **Test Accuracy:** **99.90%** (`999 / 1000` correct predictions)
- **Test Loss:** `0.0105`
- **Macro Precision / Recall / F1-Score:** `99.90%` / `99.90%` / `99.90%`
- **Only Misclassification:** `Nayontara` → `Devilbackbone`

---

## Dataset Overview

- **Source:** Kaggle (`bijlyborkatullah/medicinal-plant-bijly-withbg`)
- **Folder Name:** `Medicinal Plant-Bijly-withBG`
- **Total Images:** `5,000` across `10` classes
  - **Training Set:** `3,500` images
  - **Validation Set:** `500` images
  - **Test Set:** `1,000` images (`100` images per class)

### Classes (10)
`Bohera`, `Devilbackbone`, `Haritoki`, `Lemongrass`, `Nayontara`, `Neem`, `Pathorkuchi`, `Thankuni`, `Tulsi`, `Zenora`

---

## Model Comparison (Dataset-2)

| Model | Framework | Frozen Test Accuracy | Fine-Tuned Test Accuracy | Change |
| :--- | :--- | :---: | :---: | :---: |
| Xception | TensorFlow/Keras | 97.70% | 97.80% | +0.10 pp |
| VGG16 | TensorFlow/Keras | 95.20% | 96.80% | +1.60 pp |
| ResNet50 | TensorFlow/Keras | 95.90% | 98.00% | +2.10 pp |
| DenseNet201 | TensorFlow/Keras | 99.10% | 99.00% | -0.10 pp |
| InceptionV3 | TensorFlow/Keras | 96.70% | 97.20% | +0.50 pp |
| EfficientNetV2B0 | TensorFlow/Keras | 98.70% | 98.40% | -0.30 pp |
| **ViT (`vit-base-patch16-224`)** | **PyTorch / Transformers** | **99.80%** | **99.90%** | **+0.10 pp** |

*Additional logged metrics:*
- **Xception:** Frozen test loss `0.0645`, fine-tuned test loss `0.0640`, macro precision `97.82%`, macro recall `97.80%`, macro F1-score `97.80%`.
- **ViT (Fine-Tuned):** Test loss `0.01053`, macro precision `99.90%`, macro recall `99.90%`, macro F1-score `99.90%`.

---

## Training Setup

### 1. CNN Models (TensorFlow/Keras)
- **Models:** Xception, VGG16, ResNet50, DenseNet201, InceptionV3, EfficientNetV2B0 (ImageNet weights)
- **Input Size:** `299 × 299 × 3` | **Batch Size:** `32`
- **Data Augmentation:** `RandomFlip("horizontal")`, `RandomRotation(0.10)`, `RandomZoom(0.10)`, `RandomContrast(0.10)`
- **Classification Head:** `GlobalAveragePooling` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(10, softmax)`
- **Stage 1 (Frozen Base):** `Adam(lr=1e-3)`, up to `10` epochs
- **Stage 2 (Fine-Tuning):** `Adam(lr=1e-5)`, up to `10` epochs
  - *Xception:* last 30 layers unfrozen
  - *VGG16:* `block5` layers unfrozen
  - *ResNet50, DenseNet201, InceptionV3, EfficientNetV2B0:* last 30 layers unfrozen (keeping `BatchNormalization` layers frozen)
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7)`

### 2. Vision Transformer (PyTorch + Hugging Face Transformers)
- **Pretrained Model:** `google/vit-base-patch16-224`
- **Input Size:** `224 × 224 × 3` | **Batch Size:** `32`
- **Normalization:** `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`
- **Loss Function:** `CrossEntropyLoss`
- **Stage 1 (Frozen Backbone):** Only classifier head trainable, `AdamW(lr=1e-3)`, up to `10` epochs, early stopping (`patience=3`)
- **Stage 2 (Fine-Tuning):** Last 2 Transformer encoder blocks + final `LayerNorm` + classifier head trainable, `AdamW(lr=1e-5, weight_decay=0.01)`, up to `10` epochs, early stopping (`patience=3`)

---

## Evaluation & Inference

- Per-model evaluation on the `1,000`-image test set using:
  - Test Accuracy & Test Loss
  - Classification Report (`sklearn.metrics.classification_report`)
  - Confusion Matrix (`ConfusionMatrixDisplay`)
  - Combined Frozen + Fine-Tuning Training/Validation Accuracy & Loss curves
  - Overall bar charts comparing all 7 architectures (best accuracy & Frozen vs. Fine-Tuned)
- **XAI Preparation:** Loads the saved fine-tuned ViT checkpoint (`checkpoint["model_state_dict"]`) and performs a single-image inference check using `AutoImageProcessor` on a sample `Neem` test image.

---

## Saved Model Checkpoints

The notebook saves trained models to `/kaggle/working/`:
- `Dataset2_Xception_97_80.keras`
- `Dataset2_VGG16_96_80.keras`
- `Dataset2_ResNet50_98_00.keras`
- `Dataset2_DenseNet201_99_00.keras`
- `Dataset2_InceptionV3_97_20.keras`
- `Dataset2_EfficientNetV2B0_98_40.keras`
- `Dataset2_ViT_Frozen_99_80.pth`
- `Dataset2_ViT_FineTuned_99_90.pth`

*(Note: Trained model weights are not committed directly to Git due to file size limits. Run the notebook on Kaggle or link externally via Kaggle / Google Drive / Hugging Face.)*

---

## Environment

- **Platform:** Kaggle Notebooks (GPU: Tesla T4)
- **Python:** `3.12.13`
- **Core Libraries:**
  - `tensorflow` / `keras`
  - `torch` (`2.10.0+cu128`) & `torchvision`
  - `transformers` (`5.0.0`)
  - `scikit-learn`, `matplotlib`, `numpy`, `Pillow`

---

## How to Run

1. Open the `.ipynb` notebook on **Kaggle** (or Jupyter/Colab with GPU enabled).
2. Attach the Kaggle dataset: `bijlyborkatullah/medicinal-plant-bijly-withbg`.
3. Enable **GPU (T4)** accelerator and **Internet** access (required to download pretrained ImageNet and Hugging Face weights).
4. Update the dataset path if running outside Kaggle, then run the cells sequentially.

```bash
git clone [https://github.com/]https://github.com/nabil-hasan19/https://github.com/nabil-hasan19/medicinal-plant-classification.git
cd https://github.com/nabil-hasan19/medicinal-plant-classification
```
