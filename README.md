# 🍅 Tomato Leaf Disease Detection using Deep Learning

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch)
![TorchVision](https://img.shields.io/badge/TorchVision-Latest-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research-success)

</p>

---

## 📌 Project Overview

Tomato leaf diseases are one of the major causes of crop yield loss worldwide. Early identification of diseases helps farmers take preventive action and improve productivity.

This project presents a **Deep Learning-based Tomato Leaf Disease Detection System** developed using **PyTorch**. Multiple state-of-the-art deep learning architectures are implemented, trained, evaluated, and compared on both laboratory and real-world tomato leaf datasets.

The project also includes traditional Machine Learning models for benchmarking and provides comprehensive evaluation metrics, visualization, and explainability using Grad-CAM.

---

# 🎯 Objectives

- Develop an automated tomato leaf disease classification system.
- Compare multiple deep learning architectures.
- Benchmark against traditional machine learning algorithms.
- Evaluate model performance on both controlled and real-world datasets.
- Build a modular and reusable PyTorch pipeline for future deployment.

---

# 🍅 Dataset

The project uses two publicly available datasets.

## 1. PlantVillage Tomato Dataset

- Laboratory-captured leaf images
- Clean background
- High-quality images
- Used for model training and validation

Disease Classes:

- Tomato Bacterial Spot
- Tomato Early Blight
- Tomato Healthy
- Tomato Late Blight
- Tomato Leaf Mold
- Tomato Septoria Leaf Spot
- Tomato Spider Mites
- Tomato Target Spot
- Tomato Mosaic Virus
- Tomato Yellow Leaf Curl Virus

---

## 2. PlantDoc Tomato Dataset

- Real-world field images
- Complex backgrounds
- Different lighting conditions
- Used for external validation and generalization testing

---

# 🧠 Implemented Models

## Traditional Machine Learning

- Support Vector Machine (SVM)
- Random Forest
- Decision Tree
- K-Nearest Neighbors (KNN)

---

## Deep Learning Models

- ✅ Custom CNN
- ✅ ResNet50
- ✅ DenseNet121
- 🚧 EfficientNetB0
- 🚧 Vision Transformer (ViT)
- ⏳ TransDeepLab (Planned)

---

# 📂 Repository Structure

```text
Tomato-Leaf-Disease-Detection/

│
├── notebooks/
│
├── preprocessing/
│
├── Model_Summaries/
│
├── results/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# ⚙️ Technologies Used

- Python
- PyTorch
- TorchVision
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Scikit-learn
- Jupyter Notebook
- CUDA
- Git
- GitHub

---

# 📊 Evaluation Metrics

Each model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix
- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy
- Inference Time
- Model Size

---

# 📈 Model Comparison

The project compares multiple models based on:

- Classification Accuracy
- Precision
- Recall
- F1 Score
- Training Time
- Inference Time
- Model Size
- Generalization Performance

Comparison plots and tables are included in the repository.

---

# 🔥 Features

- End-to-end PyTorch implementation
- Transfer Learning
- Custom CNN Architecture
- Machine Learning Baselines
- Vision Transformer
- Grad-CAM Visualization
- Confusion Matrix Generation
- Automatic Evaluation Pipeline
- Publication-ready plots and tables

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/hackmayu/Tomato-Leaf-Disease-Detection.git
```

Move into the project

```bash
cd Tomato-Leaf-Disease-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Project Workflow

Run the notebooks in the following order:

1. Data Preprocessing
2. Custom CNN
3. Machine Learning Models
4. ResNet50
5. DenseNet121
6. EfficientNetB0
7. Vision Transformer
8. Model Evaluation
9. Model Comparison
10. Final Model Comparison
11. Grad-CAM Visualization
12. Model Summary
13. Tomato Disease Detection System

---

# 📷 Sample Outputs

The repository includes:

- Confusion Matrices
- Training Curves
- Accuracy Comparison
- Precision Comparison
- Recall Comparison
- F1 Score Comparison
- Inference Time Comparison
- Model Size Comparison

---

# 🔮 Future Work

- TransDeepLab implementation
- Hyperparameter optimization
- Web deployment using FastAPI
- Mobile application
- ONNX/TorchScript export
- Explainable AI improvements
- Additional crop disease support

---

# 📚 Citation

If you use this work in your research, please cite this repository.

---

# 👨‍💻 Author

## Mayur Jalan

**B.Tech – Electronics & Communication Engineering**

Birla Institute of Technology

### GitHub

https://github.com/hackmayu

### LinkedIn

https://www.linkedin.com/in/mayur-jalan-2bb667281

---

# 🙏 Acknowledgements

- PlantVillage Dataset
- PlantDoc Dataset
- PyTorch
- TorchVision
- Open Source AI Community

---

## ⭐ Star the Repository

If you found this project useful, please consider giving it a ⭐ on GitHub.

Your support motivates future improvements and helps others discover this project.
