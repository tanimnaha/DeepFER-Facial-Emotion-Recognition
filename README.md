# DeepFER: Facial Emotion Recognition using Transfer Learning (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Transfer Learning](https://img.shields.io/badge/Transfer%20Learning-Computer%20Vision-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

# Project Overview

DeepFER is a deep learning-based **Facial Emotion Recognition (FER)** system developed using **PyTorch** to automatically classify facial expressions into seven fundamental human emotions.

The project compares three modern **transfer learning** architectures:

- **ConvNeXt-Tiny**
- **ResNet18**
- **Swin V2 Tiny**

The complete workflow includes:

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Data Preprocessing
- Data Augmentation
- Class Imbalance Handling
- Manual Hyperparameter Tuning
- Model Training
- Model Evaluation
- Performance Benchmarking
- Emotion Prediction on Unseen Images

---

# Emotion Classes

The models classify facial expressions into the following seven emotions:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

---

# Dataset

This project uses the **FER2013** facial emotion recognition dataset.

The dataset is **not included** in this repository because of its large size.

Download the dataset from Kaggle:

**https://www.kaggle.com/datasets/msambare/fer2013**

After downloading, extract it into the project directory as:

```text
archive-3/
```

---

# Features

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Data Preprocessing
- Data Augmentation
- WeightedRandomSampler for Class Imbalance Handling
- ConvNeXt-Tiny Transfer Learning
- ResNet18 Transfer Learning
- Swin V2 Tiny Transfer Learning
- Manual Hyperparameter Tuning
- AdamW Optimizer
- Label Smoothing
- ReduceLROnPlateau Learning Rate Scheduler
- Gradient Clipping
- Early Stopping
- Model Benchmarking
- Confusion Matrix
- Classification Report
- Emotion Prediction on Unseen Images

---

# Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- OpenCV
- Pillow
- Scikit-learn
- Jupyter Notebook

---

# Project Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Data Preprocessing
5. Data Augmentation
6. Train–Validation Split
7. Class Imbalance Handling
8. ConvNeXt-Tiny (Transfer Learning)
9. ResNet18 (Transfer Learning)
10. Swin V2 Tiny (Transfer Learning)
11. Manual Hyperparameter Tuning
12. Model Evaluation
13. Model Benchmarking
14. Emotion Prediction on Unseen Images

---

# Training Configuration

The models were trained using the following configuration:

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Weight Decay | 1e-4 |
| Batch Size | 64 |
| Epochs | 35 |
| Loss Function | CrossEntropyLoss (Label Smoothing = 0.1) |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Gradient Clipping | Yes |
| Early Stopping | Yes |

---

# Model Performance

| Model | Test Accuracy | Macro F1-Score | Weighted F1-Score |
|--------|--------------:|---------------:|------------------:|
| **ConvNeXt-Tiny** | **66.06%** | **0.6553** | **0.6618** |
| **ResNet18** | **61.59%** | - | - |
| **Swin V2 Tiny** | **64.92%** | - | - |

## Best Performing Model

### ConvNeXt-Tiny

- Best Validation Accuracy: **65.80%**
- Test Accuracy: **66.06%**
- Macro F1-Score: **0.6553**
- Weighted F1-Score: **0.6618**

---

# Training Results

## ConvNeXt-Tiny

### Accuracy Curve

![ConvNeXt Accuracy](results/convnext_tiny_accuracy_curve.png)

### Loss Curve

![ConvNeXt Loss](results/convnext_tiny_loss_curve.png)

### Confusion Matrix

![ConvNeXt Confusion Matrix](results/convnext_tiny_confusion_matrix.png)

---

## ResNet18

### Accuracy Curve

![ResNet18 Accuracy](results/resnet18_accuracy_curve.png)

### Loss Curve

![ResNet18 Loss](results/resnet18_loss_curve.png)

### Confusion Matrix

![ResNet18 Confusion Matrix](results/resnet18_confusion_matrix.png)

---

## Swin V2 Tiny

### Accuracy Curve

![Swin Accuracy](results/swin_v2_tiny_accuracy_curve.png)

### Loss Curve

![Swin Loss](results/swin_v2_tiny_loss_curve.png)

### Confusion Matrix

![Swin Confusion Matrix](results/swin_v2_tiny_confusion_matrix.png)

---

# Repository Structure

```text
DeepFER-Facial-Emotion-Recognition/
│
├── DeepFER_Tanim_Naha.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── class_mapping.json
│
├── images/
│   ├── angry.jpg
│   ├── disgust.jpg
│   ├── fear.jpg
│   ├── happy.jpg
│   ├── neutral.jpg
│   ├── sad.jpg
│   └── surprise.jpg
│
└── results/
    ├── convnext_tiny_accuracy_curve.png
    ├── convnext_tiny_loss_curve.png
    ├── convnext_tiny_confusion_matrix.png
    ├── resnet18_accuracy_curve.png
    ├── resnet18_loss_curve.png
    ├── resnet18_confusion_matrix.png
    ├── swin_v2_tiny_accuracy_curve.png
    ├── swin_v2_tiny_loss_curve.png
    └── swin_v2_tiny_confusion_matrix.png
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/tanimnaha/DeepFER-Facial-Emotion-Recognition.git
```

Move into the project directory:

```bash
cd DeepFER-Facial-Emotion-Recognition
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Download the FER2013 dataset from Kaggle and place it inside:

```text
archive-3/
```

---

# Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
DeepFER_Tanim_Naha.ipynb
```

Run all notebook cells sequentially.

---

# Model Weights

The trained model weight files (`.pth`) are **not included** in this repository.

The notebook contains the complete training pipeline, allowing all three transfer learning models to be reproduced. Model weights are excluded because large files may exceed GitHub's file size limits.

---

# Results

Among the evaluated models, **ConvNeXt-Tiny** achieved the best overall performance, obtaining:

- **Best Validation Accuracy:** 65.80%
- **Test Accuracy:** 66.06%
- **Macro F1-Score:** 0.6553
- **Weighted F1-Score:** 0.6618

The project demonstrates that modern transfer learning architectures can effectively learn discriminative facial features and provide reliable facial emotion recognition on the FER2013 dataset.

---

# Future Improvements

- Train on larger and more diverse facial expression datasets.
- Explore larger transformer-based architectures.
- Investigate ensemble learning techniques.
- Apply Explainable AI (XAI) for model interpretability.
- Improve recognition under varying lighting conditions, facial poses, and occlusions.
- Deploy the model as a real-time web or mobile application.

---

# Author

**Tanim Naha**

B.Tech Computer Science & Engineering

Amity University Kolkata

GitHub: **https://github.com/tanimnaha**

---

# License

This project is intended for **educational and research purposes**.