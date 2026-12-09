# Classification-Hands-On
 
A hands-on binary classification project that predicts student depression with **Logistic Regression**, from raw data to evaluation: encoding, scaling, class imbalance handling, and ROC-AUC.
 
> 📚 **Learning project:** Built while following a course. Instead of the simpler course dataset, this version uses a more complex dataset and adds a full preprocessing workflow. Feedback and suggestions are welcome.
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline Steps](#pipeline-steps)
- [Preprocessing Decisions](#preprocessing-decisions)
- [Results](#results)
- [Key Takeaways](#key-takeaways)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Possible next steps](#possible-next-steps)
- [License and attribution](#license-and-attribution)
 
---
 
## Overview
 
The goal is to predict whether a student is depressed (`1`) or not (`0`) from demographic, academic, and lifestyle features.
 
The notebook covers:
 
- Loading the data from Kaggle with `kagglehub`
- Train/test split (before any fitting, to avoid data leakage)
- Categorical encoding (Label Encoding and One-Hot Encoding)
- Feature scaling with `StandardScaler`
- Handling class imbalance with SMOTE
- Training a Logistic Regression model
- Evaluation with Accuracy, Precision, Recall, F1-score, a confusion matrix, and ROC-AUC
 
## Dataset
 
[Student Depression Detection Dataset](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset) from Kaggle.
 
- **Task:** Binary classification, predict `Depression` (0 / 1)
- **Features:** demographic, academic, and lifestyle columns such as `Age`, `Gender`, `CGPA`, `Current_semester`, `Health_condition`, `Relationship_status`, and `Family_background`
 
The CSV file is not included in this repository. The notebook downloads it automatically with `kagglehub` when you run it.
 
## Pipeline Steps
 
| # | Step | What happens |
|---|------|--------------|
| 1 | **Setup** | Install and import libraries, read the Kaggle API token from the environment |
| 2 | **Data loading** | Download and load the dataset, check its shape, columns, and missing values |
| 3 | **Train/test split** | Encode the target, then 80/20 split stratified on the target (`random_state=72`) |
| 4 | **Label encoding** | Binary categorical columns (fit on train only) |
| 5 | **One-hot encoding** | Multi-class categorical columns (fit on train only) |
| 6 | **Standardization** | `StandardScaler` fit on train, applied to train and test |
| 7 | **Imbalanced data** | SMOTE applied to the (already scaled) training set only |
| 8 | **Model training** | `LogisticRegression` fit on the resampled training data |
| 9 | **Evaluation** | Accuracy, Precision, Recall, F1-score on train and test, plus a confusion matrix heatmap |
| 10 | **ROC curve + AUC** | Computed from predicted probabilities on the test set |
 
## Preprocessing Decisions
 
| Column | Feature Type | Action |
|---|---|---|
| Gender, Living_style, friend_circle | Nominal (binary) | Label Encoding |
| Family_background, Relationship_status, Health_condition, Marital_status, Home_division | Nominal (multi-class) | One-Hot Encoding |
| Age, Current_semester, CGPA, Cost_without_study | Numerical | Scaling |
 
## Results
 
Metrics on the (untouched) test set of 893 students:
 
| Metric    | Train  | Test   |
| --------- | ------ | ------ |
| Accuracy  | 97.45% | 95.86% |
| Precision | 97.43% | 89.19% |
| Recall    | 97.47% | 96.25% |
| F1-score  | 97.45% | 92.59% |
 
**ROC-AUC (test): 0.991**
 
> Train metrics are computed on the SMOTE-balanced training data, so they are not directly comparable with the test metrics.
 
Confusion matrix on the test set (rows: actual, columns: predicted):
 
|              | Predicted 0 | Predicted 1 |
| ------------ | ----------- | ----------- |
| **Actual 0** | 625         | 28          |
| **Actual 1** | 9           | 231         |
 
The test set keeps the original class distribution (about 73% class 0 and 27% class 1), which is why precision is lower than recall.
 
**Key observation:** Inspecting the model coefficients shows that the `Health_condition` features have by far the largest coefficients, so the model relies heavily on this feature. The very high scores suggest that one or a few features are strongly related to the target, which makes checking for potential data leakage a natural next step.
 
## Key Takeaways
 
1. **Split first, preprocess after.** Every encoder and scaler is fit on the training set only, then applied to the test set. This prevents data leakage.
2. **Scale before SMOTE.** SMOTE generates synthetic samples using distances between points, so features should be on a comparable scale first.
3. **Resample only the training set.** SMOTE is never applied to the test set, so evaluation reflects the real class distribution.
4. **Choose encoders by feature type.** Binary columns get label encoding; multi-class nominal columns get one-hot encoding.
5. **Use probabilities for ROC-AUC.** `predict_proba` gives the scores the ROC curve needs, while `predict` is used for the other metrics.
6. **Very high scores deserve a closer look.** A dominant feature like `Health_condition` is worth investigating before trusting the results.
 
## Getting Started
 
### Prerequisites
 
- Python 3 with Jupyter Notebook / JupyterLab / VS Code
- A Kaggle account to generate an API token
 
### Installation
 
Download or clone this repository. The first cell of the notebook installs the dependencies with `%pip install`, or you can install them yourself:
 
```bash
pip install numpy pandas matplotlib seaborn scikit-learn kagglehub imbalanced-learn
```
 
> `OneHotEncoder(sparse_output=...)` requires scikit-learn **1.2 or newer**.
 
### Run
 
1. **Get a Kaggle API token** from your Kaggle account settings.
2. **Create your `.env` file:** copy `.env.example` to `.env` and replace the placeholder value of `API_KEY` with your token. Do not commit your real `.env` file.
3. **Open `classification-hands-on.ipynb`** in a Jupyter-capable environment (for example VS Code with the Python and Jupyter extensions) and run all cells from top to bottom.
 
The notebook reads the token with `os.getenv("API_KEY")` and does not call `load_dotenv()`, so it relies on your environment loading the `.env` file automatically, as VS Code does. If you use a setup that does not, either set `API_KEY` as an environment variable before starting Jupyter, or install `python-dotenv` and add these two lines at the start of the setup cell:
 
```python
from dotenv import load_dotenv
load_dotenv()
```
 
### Output
 
At the end of the notebook you will have:
 
- Train and test metrics (Accuracy, Precision, Recall, F1-score)
- A confusion matrix heatmap for the test set
- A ROC curve with the ROC-AUC score
 
## Project Structure
 
```
.
├── classification-hands-on.ipynb   # Main notebook
├── .env.example                    # Template for the Kaggle API token
└── README.md
```
 
## License and attribution
 
The dataset used in this project, [Student Depression Detection Dataset](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset) by `mkhoirulmustaqim` on Kaggle, is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The dataset is not redistributed in this repository; it is downloaded from Kaggle when the notebook is run.
