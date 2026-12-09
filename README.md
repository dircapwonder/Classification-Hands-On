# Classification-Hands-On

A hands-on binary classification project that predicts student depression with **Logistic Regression**.

It was built as a practice exercise while following a course. Instead of the simpler dataset used in the course, this version works with a more complex dataset and adds a full preprocessing workflow: categorical encoding, feature scaling, and class imbalance handling.

## Dataset

[Student Depression Detection Dataset](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset) from Kaggle.

- **Target:** `Depression` (0 / 1)
- **Features:** demographic, academic, and lifestyle columns such as `Age`, `Gender`, `CGPA`, `Current_semester`, `Health_condition`, `Relationship_status`, and `Family_background`

The CSV file is not included in this repository. The notebook downloads it automatically with `kagglehub` when you run it.

## Workflow

1. **Load the data** with `kagglehub` and inspect its shape, columns, and missing values.
2. **Train-test split:** 80% / 20%, stratified by the target, `random_state=72`.
3. **Encode categorical columns** (fit on the training set only, then applied to the test set):
   - Label Encoding: `Gender`, `Living_style`, `friend_circle`
   - One-Hot Encoding: `Family_background`, `Relationship_status`, `Health_condition`, `Marital_status`, `Home_division`
4. **Scale numerical features** with `StandardScaler` (fit on the training set only): `Age`, `Current_semester`, `CGPA`, `Cost_without_study`
5. **Handle class imbalance** with `SMOTE`, applied to the training set only. The test set is left untouched.
6. **Train** a `LogisticRegression` model.
7. **Evaluate** with Accuracy, Precision, Recall, F1-score, a confusion matrix heatmap, and the ROC curve with ROC-AUC.

## Results

Metrics on the (untouched) test set of 893 students:

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 95.86% |
| Precision | 89.19% |
| Recall    | 96.25% |
| F1-score  | 92.59% |
| ROC-AUC   | 0.991  |

Confusion matrix (rows: actual, columns: predicted):

|              | Predicted 0 | Predicted 1 |
| ------------ | ----------- | ----------- |
| **Actual 0** | 625         | 28          |
| **Actual 1** | 9           | 231         |

The test set keeps the original class distribution (about 73% class 0 and 27% class 1), which is why precision is lower than recall.

## Key observation

Inspecting the model coefficients shows that the `Health_condition` features have by far the largest coefficients, so the model relies heavily on this feature. The very high scores suggest that one or a few features are strongly related to the target, which makes checking for potential data leakage a natural next step.

## Repository structure

```
Classification-Hands-On/
├── classification-hands-on.ipynb   # the full notebook
└── .env.example                    # template for the Kaggle API token
```

## Getting started

1. **Get a Kaggle API token** from your Kaggle account settings.
2. **Create your `.env` file:** copy `.env.example` to `.env` and replace the placeholder value of `API_KEY` with your token. Do not commit your real `.env` file.
3. **Open `classification-hands-on.ipynb`** in a Jupyter-capable environment (for example VS Code with the Python and Jupyter extensions) and run the cells from top to bottom. The first cell installs all required packages with `%pip install`.

The notebook reads the token with `os.getenv("API_KEY")` and does not call `load_dotenv()`, so it relies on your environment loading the `.env` file automatically, as VS Code does. If you use a setup that does not, either set `API_KEY` as an environment variable before starting Jupyter, or install `python-dotenv` and add these two lines at the start of the setup cell:

```python
from dotenv import load_dotenv
load_dotenv()
```

## License and attribution
 
The dataset used in this project, [Student Depression Detection Dataset](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset) by `mkhoirulmustaqim` on Kaggle, is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The dataset is not redistributed in this repository; it is downloaded from Kaggle when the notebook is run
