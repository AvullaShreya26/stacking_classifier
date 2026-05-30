# Breast Cancer Prediction using Stacking Classifier

## Project Overview

This project predicts whether a breast cancer tumor is **Benign** or **Malignant** using a **Stacking Classifier**, an ensemble machine learning technique that combines multiple classification models to improve prediction performance.

The project is implemented using **Python, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit**.

---

## Objective

The main objective of this project is to classify breast cancer cases accurately and demonstrate how **Stacking Ensemble Learning** can achieve better performance than individual machine learning models.

---

## Dataset

The project uses the **Breast Cancer Wisconsin Dataset** available in the Scikit-Learn library.

### Dataset Information

- Total Records: 569
- Features: 30
- Target Classes:
  - 0 → Malignant
  - 1 → Benign

### Feature Categories

The dataset contains measurements related to:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal Dimension

---

## Machine Learning Models Used

### Base Learners

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

### Meta Learner

- Logistic Regression

### Ensemble Technique

- Stacking Classifier

---

## Project Workflow

1. Data Collection
2. Data Understanding
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Train-Test Split
6. Training Individual Models
7. Building Stacking Classifier
8. Model Evaluation
9. Model Comparison
10. Streamlit Deployment

---

## Evaluation Metrics

The following classification metrics are used:

- Accuracy
- Precision
- Recall
- F1 Score

---

## Visualizations Included

### EDA

- Correlation Heatmap
- Class Distribution Plot

### Model Evaluation

- Model Comparison Graph
- Confusion Matrix Heatmap

---

## Streamlit Application Features

### Home Page

- Project Overview
- Model Information
- Dataset Information

### Dataset Page

- Dataset Preview
- Statistical Summary

### EDA Page

- Correlation Heatmap
- Class Distribution Visualization

### Performance Page

- Accuracy
- Precision
- Recall
- F1 Score
- Model Comparison Table
- Model Comparison Graph
- Confusion Matrix

### Prediction Page

- CSV File Upload
- Batch Prediction
- Download Prediction Results

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## Files in Project

```text
Breast_Cancer_Stacking_Classifier/

│
├── stacking_classifier.ipynb
├── app.py
├── stacking_classifier.pkl
├── README.md
└── requirements.txt
```

---

## How to Run

### Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### Run Streamlit Application

```bash
streamlit run app.py
```

---

## Conclusion

This project demonstrates the effectiveness of the **Stacking Classifier** by combining multiple machine learning models to improve classification performance. The ensemble model leverages the strengths of Logistic Regression, Decision Tree, and Random Forest classifiers, resulting in robust and accurate breast cancer prediction.

---

