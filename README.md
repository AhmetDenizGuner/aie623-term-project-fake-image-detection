# 🕵️‍♂️ AI vs. Human Image Detection in Low-Resource Settings

## 📌 Project Overview
This project aims to detect **AI-generated images (Deepfakes)** versus **Real images** under **Small Data ($N=1000$)** and **Low Resolution ($64 \times 64$)** constraints. The study investigates whether high-performance detection is possible without massive computational resources.

**Dataset Source:** [Kaggle - CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/97c52dbae208af8189b94d549ab0f2dfd90c3f5b14700d8506ba358d1a2d5c6f/data)

**Key Architectures Compared:**
1.  **KNN (K-Nearest Neighbors):** Baseline model (Pixel-based distance).
2.  **SVM (Support Vector Machine):** Traditional ML with RBF Kernel.
3.  **ResNet50:** Transfer Learning (Pre-trained on ImageNet).
4.  **Simple CNN:** A custom, lightweight Convolutional Neural Network designed for this specific task.

---

## 📂 Project Structure

Ensure your project directory looks like this:

```text
AI_Detection_Project/
│
├── data/                       # Original Dataset (For local training)
│   ├── train_data/             # Contains images and CSV
│   └── subset_train.csv
│
├── instructor-data/            # Demo Dataset (Generated for testing)
│   ├── train_data/             # Contains images and CSV
│   └── subset_train.csv
│
├── instructor-data.zip         # ZIPPED Demo Data (REQUIRED for Google Colab)
├── main.ipynb                  # 💻 Main Notebook (For Local Execution)
├── main_colab.ipynb            # ☁️ Colab Notebook (Pre-configured for Cloud)
├── requirements.txt            # Python dependencies
└── README.md                   # Project Documentation
```

## 🛠️ Installation & Requirements
To run this project locally, install the required Python libraries using the command below:

```bash
pip install numpy pandas matplotlib opencv-python scikit-learn tensorflow notebook
```

## 🚀 How to Run
You can execute the project in two different environments.

### 1️⃣ Option 1: Google Colab (Recommended for Instructor)
This version is pre-configured to handle data extraction automatically.
1. Open Google Colab.
2. Upload the `main_colab.ipynb` file (File > Upload Notebook).
3. Click the Files (Folder Icon) on the left sidebar.
4. Drag and drop the `instructor-data.zip` file into the files area.
   *(Do not unzip it manually; the notebook handles extraction automatically.)*
5. Go to **Runtime > Run all**.
   *The script will detect the zip file, extract the dataset, and start the pipeline.*

### 2️⃣ Option 2: Local Environment (Jupyter / PyCharm)
Use this option if you have the full dataset on your machine.
1. Ensure the `data` folder is present in the project root.
2. Open `main.ipynb`.
3. Run the notebook cells sequentially.

## ⚙️ Configuration (Switching Modes)
The code is designed to switch between **Instructor Mode (Demo)** and **Full Training Mode**.
You can change the dataset path in the code configuration section:

```python
# --- CONFIGURATION ---
import os

# To use the full dataset (Local):
DATA_FOLDER = 'data'

#DEMO MOD (For quick test - 200 Image)
#DATA_FOLDER = 'instructor-data'
```
*Note: In `main_colab.ipynb`, this switching is handled automatically.*

## 📊 Experimental Results
All models were evaluated on an independent Test Set.

| Model | Accuracy | Key Takeaway |
|-------|----------|--------------|
| **KNN** | 56.5% | Failed. Pixel distance is not enough for detection. |
| **SVM** | 86.5% | High Success. RBF Kernel effectively separates artifacts. |
| **ResNet50** | 86.0% | Good, but suffered from slight underfitting due to small data. |
| **Simple CNN** | 87.0% | Best Performer. Lightweight architecture adapted best to the task. |

## 👤 Author
**Student Name:** Ahmet Deniz Güner
**Student Number:** N25123284
**Course:** AIE 623
**Date:** January 04.2026

