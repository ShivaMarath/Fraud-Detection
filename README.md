# Credit Card Fraud Detection

## Problem Statement
Credit card fraud is a significant problem for financial institutions. Detecting fraudulent transactions accurately and quickly prevents revenue loss and protects customers. This project demonstrates a classic Machine Learning pipeline to identify fraudulent transactions in a highly imbalanced dataset.

## Dataset
This project uses a synthetic dataset generated via `scikit-learn` that mimics the properties of real-world credit card fraud data (where fraud cases are typically < 1% of the data). In a real-world scenario, you can easily swap this with the Kaggle Credit Card Fraud Detection dataset.

## Workflow & Methodology
1. **Exploratory Data Analysis (EDA):** Visualizing the extreme class imbalance.
2. **Data Preprocessing:** Scaling features and splitting the dataset.
3. **Handling Class Imbalance:** Using SMOTE (Synthetic Minority Over-sampling Technique) to oversample the minority (fraud) class in the training set.
4. **Model Training:** Training multiple models:
   - Logistic Regression (Baseline)
   - Random Forest
5. **Evaluation:** Evaluating models using Precision, Recall, F1-Score, Confusion Matrices, and Precision-Recall AUC, as standard Accuracy is misleading for imbalanced data.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python fraud_detection.py
   ```
3. Check the output logs and the generated visualization images (`.png` files) in this directory.
