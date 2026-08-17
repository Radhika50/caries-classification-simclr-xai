# Dental Caries Classification with Self-Supervised Contrastive Learning + Explainable AI

A deep learning pipeline for multi-stage dental caries classification from intraoral images. The project combines **SimCLR-style self-supervised contrastive pretraining** with **supervised fine-tuning** on a ResNet-18 backbone, and uses **Grad-CAM** to make predictions interpretable. It benchmarks this approach against a from-scratch CNN and a standard ImageNet-pretrained transfer-learning baseline.

This repo accompanies the paper _"Self-Supervised Contrastive Representation Learning for Multi-Stage Dental Caries Classification with Explainable AI"_ (ICC-CNS 2026).

---

## Highlights

| Model                                    | Accuracy   | MCC        |
| ---------------------------------------- | ---------- | ---------- |
| Scratch CNN                              | 82.67%     | 0.7286     |
| Supervised ResNet-18 (Transfer Learning) | 96.67%     | 0.9480     |
| **SSL + ResNet-18 (SimCLR, proposed)**   | **97.33%** | **0.9583** |

- **3-class classification:** No Caries, Early-Stage Caries, Advanced Caries
- **Dataset:** [CariesSpectra](https://data.mendeley.com/datasets/9jnf2jvghy/2) — 2,000 intraoral images (Mendeley)
- **Explainability:** Grad-CAM heatmaps localize prediction-relevant tooth regions
- **Low-label robustness:** SSL pretraining outperforms supervised transfer learning when only 10–50% of labels are available
- **Demo:** Interactive Gradio app for uploading an image and getting predictions + Grad-CAM overlay across all three models

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_training_pipeline.ipynb
│   └── 02_gradio_demo_app.ipynb
├── requirements.txt
└── README.md
```

> **Note:** The notebooks were originally developed in Google Colab and read/write model checkpoints from Google Drive (`/content/drive/MyDrive/caries_checkpoints`). Update `SAVE_DIR` / `WORK_DIR` paths at the top of each notebook if running locally or on a different platform.

---

## Method Overview

1. **Data preparation** — CariesSpectra intraoral images, resized to 224×224, split 70/15/15 (train/val/test)
2. **Self-supervised pretraining (SimCLR)** — ResNet-18 encoder + 2-layer MLP projection head trained with NT-Xent contrastive loss (50 epochs, batch size 32, temperature τ=0.5) on unlabeled images with aggressive augmentation (crop, flip, color jitter, grayscale, Gaussian blur)
3. **Supervised fine-tuning** — Projection head discarded, classification head attached, fine-tuned on labeled data with cross-entropy loss (30 epochs, reduced LR)
4. **Baselines** — (a) lightweight CNN trained from scratch, (b) ResNet-18 pretrained on ImageNet + fine-tuned
5. **Explainability** — Grad-CAM applied to the final convolutional layer of ResNet-18 to visualize prediction-relevant regions
6. **Evaluation** — Accuracy, Matthews Correlation Coefficient (MCC), AUC, 95% confidence intervals, confusion matrices, per-class ROC curves, McNemar statistical test, low-label-fraction robustness experiments

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/Radhika50/caries-classification-simclr-xai.git
cd caries-classification-simclr-xai
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get the dataset

Download the **CariesSpectra** dataset from [Mendeley Data](https://data.mendeley.com/datasets/9jnf2jvghy/2) and place it according to the path expected in `notebooks/01_training_pipeline.ipynb` (update `WORK_DIR`).

### 4. Run the training pipeline

Open `notebooks/01_training_pipeline.ipynb` in Jupyter/Colab and run cells sequentially. This will:

- Pretrain the SimCLR encoder
- Fine-tune all three models (scratch CNN, supervised ResNet-18, SSL+ResNet-18)
- Generate evaluation metrics, confusion matrices, ROC curves, and Grad-CAM visualizations

### 5. Try the demo

Open `notebooks/02_gradio_demo_app.ipynb` (requires trained checkpoints from step 4) to launch an interactive Gradio interface for single-image inference with Grad-CAM overlays.

---

## Dataset Citation

```bibtex
@misc{himel2023cariesspectra,
  title  = {CariesSpectra: A Dataset of Enamel Caries},
  author = {Himel, G. M. S. and Islam, M. M. and Hannan, U. H.},
  year   = {2023},
  howpublished = {\url{https://data.mendeley.com/datasets/9jnf2jvghy/2}}
}
```

---

## Disclaimer

This project is a research prototype for academic purposes and is **not** a certified medical diagnostic tool. It should not be used for clinical decision-making without validation by a licensed dental professional.
