# Customer Churn Prediction using Logistic Regression

An end-to-end machine learning pipeline that predicts whether a telecom customer is likely to churn, built on the Telco Customer Churn dataset.

## Problem Statement

Customer churn is a major challenge for telecom companies — losing customers directly affects business growth. This project builds a classification model to predict whether a customer will leave the company (`Churn = 1`) or stay (`Churn = 0`), based on their account and service information.

## Dataset

- **Source:** [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- **Size:** ~7,043 customers, 21 features
- **Target variable:** `Churn` (0 = did not churn, 1 = churned)
- **Features include:** gender, tenure, contract type, payment method, monthly charges, total charges, internet/phone service details

## Project Pipeline

**1. Exploratory Data Analysis**
- Explored dataset shape, column types, and target distribution
- Checked for missing values
- Visualized numerical and categorical features using bar charts, histograms, boxplots, and a correlation heatmap

**2. Data Preprocessing**
- Removed the non-predictive `CustomerID` column
- Converted `TotalCharges` to numeric format
- One-hot encoded categorical variables
- Standardized numerical features using `StandardScaler`
- Split data into training and test sets

**3. Model Building**
- Trained a **Logistic Regression** model
- Hyperparameters: `penalty='l2'`, `C=1.0`, `solver='lbfgs'`, `max_iter=1000`

**4. Model Evaluation**

| Metric | Score |
|---|---|
| Accuracy | 0.8211 |
| Precision (churn class) | 0.6862 |
| Recall (churn class) | 0.5979 |
| F1-Score (churn class) | 0.6390 |
| ROC-AUC | 0.8622 |

**5. Interpretation**
- Longer tenure was strongly associated with lower churn probability
- Certain payment methods and contract types were associated with higher churn probability
- Logistic Regression coefficients gave a directly interpretable view of each feature's effect on churn likelihood

## Limitations

- Assumes a linear relationship between features and the log-odds of churn
- Dataset is mildly imbalanced (~27% churn rate), which caps recall on the churn class
- Some potentially relevant customer factors aren't captured in the dataset

## Future Work

- Apply SMOTE to address class imbalance
- Compare performance against Random Forest and XGBoost
- Additional feature engineering (e.g., tenure buckets, interaction terms)
- Hyperparameter tuning

## Tech Stack

Python, Pandas, NumPy, scikit-learn, Seaborn, Matplotlib

## Repository Structure

```
├── Minor_Project_4.ipynb        # Full notebook: EDA, preprocessing, modeling, evaluation
├── Minor_Project_4_Report.pdf   # Written project report
└── README.md
```

## How to Run

1. Clone the repository
2. Install dependencies: `pip install pandas numpy scikit-learn seaborn matplotlib`
3. Download the dataset from Kaggle and update the file path in the notebook
4. Run `Minor_Project_4.ipynb` cell by cell

## Author

Darshan — B.Tech student specializing in AI/ML
