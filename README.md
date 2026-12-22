# XAI-DSCSA: Explainable Deep Semi-Supervised Convolutional Sparse Autoencoder for Facial Expression Recognition

[![Paper](https://img.shields.io/badge/Paper-Springer%20SIVP%202025-blue)](https://link.springer.com/article/10.1007/s11760-025-03984-1)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-Publication-00CCBB)](https://www.researchgate.net/publication/389709449_XAI-DSCSA_explainable-AI-based_deep_semi-supervised_convolutional_sparse_autoencoder_for_facial_expression_recognition)
![Python](https://img.shields.io/badge/Python-3-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)

This is the official code for our peer-reviewed paper, published in **Signal, Image and Video Processing (Springer, 2025)**:

> **XAI-DSCSA: explainable-AI-based deep semi-supervised convolutional sparse autoencoder for facial expression recognition**
> **Author:** Mohana Murugan ([GitHub](https://github.com/Mohana-Murugan))  
> 📄 [Springer](https://link.springer.com/article/10.1007/s11760-025-03984-1) · [ResearchGate](https://www.researchgate.net/publication/389709449_XAI-DSCSA_explainable-AI-based_deep_semi-supervised_convolutional_sparse_autoencoder_for_facial_expression_recognition) · DOI: [10.1007/s11760-025-03984-1](https://doi.org/10.1007/s11760-025-03984-1)

---

## Highlights

- **98% accuracy on CK+ and 93% on JAFFE.** It beats CNN, DenseNet-121 and a standard convolutional autoencoder (CAE) baseline.
- **Semi-supervised learning.** A convolutional sparse autoencoder first learns facial features from unlabeled images. The trained encoder is then fine-tuned with only a small labeled set.
- **Explainable AI.** **Grad-CAM** and **LIME** show which facial regions (eyes, mouth, brows) drive each prediction.
- **Efficient.** It has the lowest training time (55 s on CK+) and testing time (2 s) of all compared models. Reconstructions reach a PSNR of 70.67 dB (CK+) and 71.92 dB (JAFFE).

## Problem

Deep facial expression recognition (FER) models usually need large labeled datasets and behave as black boxes. Labeling emotions is expensive and subjective, and in sensitive domains (healthcare, HCI, driver monitoring) users need to know **why** a model made a decision. XAI-DSCSA tackles both problems. It learns from unlabeled data first, and it explains every prediction.

## Method

![Framework overview](Results/framework_overview.png)

1. **Unsupervised pretraining.** A convolutional sparse autoencoder (Conv + ReLU, batch normalization, max pooling, sparsity constraint) reconstructs 48×48 grayscale faces. It is trained with an **SSIM loss**, so it keeps the facial structure.
2. **Semi-supervised fine-tuning.** The decoder is discarded. The pretrained encoder is topped with Flatten → Dense(128) → Softmax and fine-tuned on labeled samples to classify 7 emotions.
3. **Explainability.** Grad-CAM heatmaps and LIME superpixel explanations show the regions that drive each prediction.

![DSCSA architecture](Results/dscsa_architecture.png)

## Results

### Comparison with baselines

**CK+**

| Model | Precision | Recall | F1-Score | Accuracy | Train Time | Test Time | PSNR (dB) |
|---|---|---|---|---|---|---|---|
| CNN | 0.67 | 0.63 | 0.63 | 0.77 | 80 s | 6 s | – |
| DenseNet-121 | 0.95 | 0.94 | 0.94 | 0.94 | 74 s | 4 s | – |
| CAE | 0.95 | 0.96 | 0.96 | 0.96 | 60 s | 2 s | 68.65 |
| **DSCSA (ours)** | **0.97** | **0.99** | **0.98** | **0.98** | **55 s** | **2 s** | **70.67** |

**JAFFE**

| Model | Precision | Recall | F1-Score | Accuracy | Train Time | Test Time | PSNR (dB) |
|---|---|---|---|---|---|---|---|
| CNN | 0.77 | 0.81 | 0.77 | 0.78 | 75 s | 4.3 s | – |
| DenseNet-121 | 0.86 | 0.87 | 0.86 | 0.86 | 62 s | 3.5 s | – |
| CAE | 0.90 | 0.91 | 0.90 | 0.90 | 58 s | 3.5 s | 69.90 |
| **DSCSA (ours)** | **0.93** | **0.94** | **0.93** | **0.93** | **52 s** | **2.5 s** | **71.92** |

### Autoencoder reconstruction loss

![Autoencoder loss curves](Results/autoencoder_loss_curves.png)

### Reconstructions and classifier training curves

![Reconstruction and training curves](Results/reconstruction_and_training_curves.png)

### Confusion matrices and ROC curves

![Confusion matrix and ROC](Results/confusion_matrix_and_roc.png)

### Explainability: Grad-CAM

The heatmaps show that the model attends to expression-relevant regions, such as the mouth for *surprise* and *happy* and the nose and brow area for *disgust*.

![Grad-CAM](Results/gradcam_and_comparison_tables.png)

### Explainability: LIME

![LIME explanations](Results/lime_explanations.png)

## Datasets

| Dataset | Images used | Classes |
|---|---|---|
| [CK+](https://www.jeffcohn.net/Resources/) (CK+48) | 981 | Anger, Contempt, Disgust, Fear, Happy, Sadness, Surprise |
| [JAFFE](https://zenodo.org/record/3451524) | 213 | Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise |

All images are converted to grayscale and resized to 48×48. The datasets are not included in this repo because of their licenses. Download them from the official sources.

## Repository structure

```
.
├── Deep Semi-Supervised CSA.ipynb   # Proposed DSCSA: sparse AE pretraining (SSIM loss), fine-tuning, metrics, PSNR
├── Vanilla_Autoencoder.ipynb        # Baseline: fully-connected autoencoder + classifier
├── Results/                         # Figures and tables from the paper
└── README.md
```

## Getting started

The notebooks were built for **Google Colab**.

1. Open a notebook in Colab, for example [Vanilla_Autoencoder.ipynb](https://colab.research.google.com/github/Mohana-Murugan/FER-Autoencoder/blob/main/Vanilla_Autoencoder.ipynb).
2. Upload CK+ or JAFFE to Google Drive and update `data_path` in the data-loading cell.
3. Run all cells. The dependencies are installed in the first cells:
   ```bash
   pip install numpy opencv-python pillow tensorflow keras imutils scikit-learn scikit-image matplotlib scikit-plot
   ```

**Tech stack:** Python, TensorFlow/Keras, OpenCV, scikit-learn, LIME, Grad-CAM, Matplotlib

## Citation

If you find this work useful, please cite the paper:

```bibtex
@article{xaidscsa2025,
  title   = {XAI-DSCSA: explainable-AI-based deep semi-supervised convolutional sparse autoencoder for facial expression recognition},
  author  = {Murugan, Mohana and others},
  journal = {Signal, Image and Video Processing},
  publisher = {Springer},
  year    = {2025},
  doi     = {10.1007/s11760-025-03984-1}
}
```
