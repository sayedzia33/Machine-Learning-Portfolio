# Regularized Logistic Regression from Scratch on Heart Disease Dataset

## Project Overview

This project implements **Logistic Regression from scratch using Python and NumPy**, with L2 regularization and batch gradient descent.

The goal was to understand how logistic regression works internally rather than relying entirely on Scikit-learn. I implemented the core mathematical components, trained the model on a real-world heart disease dataset, evaluated its performance, and compared the results with Scikit-learn's Logistic Regression implementation.

This project is part of my practical journey in Machine Learning, focusing on understanding optimization, cost functions, gradients, regularization, and model evaluation.

## Objectives

- Understand the mathematics behind logistic regression.
- Implement the sigmoid activation function.
- Implement binary cross-entropy cost.
- Implement L2 regularization.
- Calculate gradients manually using NumPy.
- Train the model using batch gradient descent.
- Evaluate classification performance.
- Compare a custom implementation with Scikit-learn.

## Dataset

**Heart Disease Dataset**

The dataset contains clinical measurements used to predict the presence or absence of heart disease.

- Original records: 1,025
- Exact duplicate records identified: 723
- Records remaining after deduplication: 302
- Input features: 13
- Target variable: `target`

Target values:

- `0`: No heart disease
- `1`: Heart disease

The dataset was loaded from the Kaggle dataset:

[Heart Disease Dataset – Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

**Data preparation:** Exact duplicate rows were removed before splitting the data. The dataset was then divided into training and testing sets using an 80/20 stratified split.

> Note: Removing exact duplicate rows does not establish that all records represent distinct patients. Dataset provenance and duplicate handling should be considered when interpreting the results.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Kaggle

## Machine Learning Workflow

The project follows these main steps:

1. Load and inspect the dataset.
2. Check missing values and duplicate records.
3. Remove exact duplicate rows.
4. Separate input features and target variable.
5. Split the data into training and testing sets.
6. Apply Z-score normalization using `StandardScaler`.
7. Implement logistic regression components from scratch.
8. Add L2 regularization.
9. Train the model using gradient descent.
10. Generate predictions and probabilities.
11. Evaluate model performance.
12. Compare results with Scikit-learn.

## Logistic Regression Implementation

The custom implementation consists of the following functions:

| Function | Purpose |
|---|---|
| `sigmoid()` | Converts linear scores into probabilities. |
| `compute_cost()` | Calculates binary cross-entropy loss. |
| `compute_cost_reg()` | Adds L2 regularization to the cost. |
| `compute_gradient()` | Calculates gradients for weights and bias. |
| `compute_gradient_reg()` | Adds the regularization gradient to the weights. |
| `gradient_descent()` | Updates model parameters iteratively. |

### 1. Sigmoid Function

The sigmoid function converts the model's linear output into a probability between 0 and 1.

\[
g(z)=\frac{1}{1+e^{-z}}
\]

Where:

\[
z=w^Tx+b
\]

### 2. Binary Cross-Entropy Cost

The cost function measures the difference between predicted probabilities and actual labels.

\[
J(w,b)=-\frac{1}{m}\sum_{i=1}^{m}
[y^{(i)}\log(f_{w,b}(x^{(i)}))
+(1-y^{(i)})\log(1-f_{w,b}(x^{(i)}))]
\]

### 3. L2 Regularization

L2 regularization penalizes large weights to help reduce overfitting.

\[
J_{reg}(w,b)=J(w,b)+\frac{\lambda}{2m}\sum_{j=1}^{n}w_j^2
\]

The bias term is not regularized.

### 4. Gradient Descent

The model learns by repeatedly updating its weights and bias using the calculated gradients.

\[
w_j := w_j-\alpha\frac{\partial J}{\partial w_j}
\]

\[
b := b-\alpha\frac{\partial J}{\partial b}
\]

Where:
- \(\alpha\) is the learning rate.
- \(m\) is the number of training examples.
- \(\lambda\) controls regularization strength.

## Training Configuration

The custom model was trained with the following settings:

| Parameter | Value |
|---|---:|
| Train/test split | 80/20 |
| Random state | 42 |
| Learning rate | 0.1 |
| Iterations | 1,500 |
| Regularization strength (λ) | 0.1 |
| Decision threshold | 0.5 |

The training cost decreased during gradient descent, indicating that the optimization process was learning model parameters.

## Model Evaluation

The custom implementation was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

### Custom Model vs. Scikit-learn

The following are the recorded results from the notebook:

| Evaluation Metric | Custom Logistic Regression | Scikit-learn |
|---|---:|---:|
| Accuracy | 78.69% | 78.69% |
| Precision | 77.78% | 77.78% |
| Recall | 84.85% | 84.85% |
| F1-score | 81.16% | 81.16% |
| ROC-AUC | 0.868 | 0.868 |

Both implementations produced matching evaluation results in this experiment.

## Visualizations

The notebook includes:

- Feature distribution visualization.
- Gradient descent convergence curve.
- Sigmoid probability visualization.
- Confusion matrix.
- ROC curve.

These visualizations help understand the model's learning process and classification performance.

## Key Learnings

Through this project, I gained practical experience with:

- Implementing logistic regression without using a prebuilt model.
- Understanding sigmoid activation and probability prediction.
- Calculating binary cross-entropy loss.
- Understanding gradients and parameter updates.
- Applying L2 regularization.
- Using feature scaling to support gradient descent.
- Evaluating classification models with multiple metrics.
- Comparing a custom implementation with a library-based model.

## Limitations

- The dataset is relatively small after duplicate removal.
- The results depend on the dataset and train/test split.
- Matching Scikit-learn results does not establish that the model generalizes well to new populations.
- This is an educational machine learning project, not a clinically validated diagnostic system.

**Important:** This model should not be used for medical diagnosis or clinical decision-making.

## Future Improvements

Possible improvements for future experiments include:

- Cross-validation.
- Hyperparameter tuning.
- Testing different regularization strengths.
- Studying polynomial feature engineering for nonlinear decision boundaries.
- Evaluating generalization on additional datasets.

## Project Status

**Completed – Educational Machine Learning Project**

This project helped me strengthen my understanding of logistic regression, gradient descent, regularization, and classification evaluation by implementing the learning process from scratch.

---

*Built as part of my Machine Learning learning journey.*
