# 2026CT05202-ML-Assignment-2
Machine Learning Assignment 2 - Adult Income Classification using five ML algorithms.
# Adult Income Classification – Machine Learning Assignment 2

**BITS ID:** 2026CT05202  
**Name:** Rajneesh Thakur  
**Programme:** M.Tech AIML  
**Course:** Machine Learning

## 1. Problem Statement

The objective of this project is to develop and compare five supervised machine learning classification algorithms to predict whether an individual's annual income is <=50K or >50K based on demographic and employment-related information.

## 2. Dataset Description

- **Dataset:** Adult Income Dataset (Census Income)
- **Source:** UCI Machine Learning Repository
- **Dataset URL:** https://archive.ics.uci.edu/dataset/2/adult
- **Total observations:** 48,842
- **Features:** 14 predictor variables
- **Target variable:** income
- **Target classes:** <=50K and >50K
- **Problem type:** Binary Classification

The dataset contains demographic, educational, employment, and financial information. After duplicate removal, 48,790 observations remained, with 52 duplicate records removed.

### Class Distribution

| Income Class | Observations | Percentage |
|---|---:|---:|
| <=50K | 37,155 | 76.07% |
| >50K | 11,687 | 23.93% |

The dataset is moderately imbalanced, with more observations belonging to the <=50K category.

## 3. Data Preprocessing

The following preprocessing steps were performed:

- Missing values were identified and examined.
- Duplicate records were identified and removed.
- Categorical variables were converted using One-Hot Encoding.
- StandardScaler was applied to Logistic Regression and KNN.
- Decision Tree, Random Forest, and Gaussian Naive Bayes were used without feature scaling.
- A stratified 80:20 train-test split was performed.
- Random State: **172**
- Preprocessing was organized using Scikit-learn Pipelines to maintain a consistent workflow.

The final training set contained 39,032 observations, while the test set contained 9,758 observations.

## 4. Machine Learning Models

Five classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

### Model Configuration

| Model | Configuration |
|---|---|
| Logistic Regression | max_iter = 3000 |
| Decision Tree | Random State = 172 |
| KNN | n_neighbors = 5, weights = distance |
| Gaussian Naive Bayes | GaussianNB |
| Random Forest | 300 estimators, Random State = 172 |

## 5. Model Performance Comparison

All five models were evaluated using Accuracy, AUC, macro Precision, macro Recall, F1-score, and Matthews Correlation Coefficient (MCC).

| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8539 | 0.9075 | 0.8121 | 0.7644 | 0.7835 | 0.5746 |
| Decision Tree | 0.8169 | 0.7475 | 0.7486 | 0.7475 | 0.7480 | 0.4960 |
| KNN | 0.8320 | 0.8562 | 0.7718 | 0.7517 | 0.7607 | 0.5232 |
| Naive Bayes | 0.7937 | 0.8292 | 0.7294 | 0.6265 | 0.6449 | 0.3406 |
| Random Forest | **0.8541** | 0.9027 | 0.8085 | **0.7724** | **0.7876** | **0.5797** |

### Model Performance Observations

**Logistic Regression:** Provided a strong baseline, achieving the highest AUC of 0.9075 and competitive performance across the other metrics.

**Decision Tree:** Captured nonlinear relationships but achieved lower overall performance than Random Forest, indicating the benefit of ensemble learning.

**KNN:** Achieved competitive classification results and benefited from feature scaling, although distance calculations can become expensive with larger datasets.

**Gaussian Naive Bayes:** Offered computational efficiency but achieved comparatively lower performance due to its distributional and conditional-independence assumptions.

**Random Forest:** Achieved the highest Accuracy, Recall, F1-score, and MCC. Combining multiple decision trees helped capture complex relationships and improve overall classification performance.

## 6. Overall Winner

**Random Forest (Ensemble)** was selected as the overall winner based on its combined evaluation performance.

- Accuracy: 85.41%
- AUC: 0.9027
- Macro Precision: 0.8085
- Macro Recall: 0.7724
- Macro F1-score: 0.7876
- MCC: 0.5797

Although Logistic Regression achieved the highest AUC, Random Forest demonstrated the strongest overall results across the selected evaluation criteria.

## 7. Visualizations

The project includes the following visualizations:

- Target-class distribution
- Comparison of all six evaluation metrics
- Confusion matrices for all five models
- Individual model confusion matrices

These visualizations help compare model performance and identify classification errors.

## 8. Project Structure

```text
2026CT05202-ML-Assignment-2/
│
├── README.md
├── requirements.txt
├── test_data.csv
├── 2026CT05202_ML_Assignment_2.ipynb
│
├── model/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── naive_bayes.joblib
│   └── random_forest_ensemble.joblib
│
└── output/
    ├── model_comparison.csv
    ├── all_metrics_comparison.png
    ├── class_distribution.png
    ├── all_confusion_matrices.png
    ├── model_performance_observations.csv
    └── run_summary.json
```

## 9. Requirements

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

The project uses:

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## 10. Execution Instructions

1. Clone or download the GitHub repository.
2. Install the required dependencies.
3. Open `2026CT05202_ML_Assignment_2.ipynb` in Google Colab or Jupyter Notebook.
4. Execute the notebook cells sequentially.
5. Review the model comparison table and generated visualizations.
6. Find the trained models and output files in their respective folders.

## 11. GitHub Repository

**Repository:** https://github.com/2026ct05202/2026CT05202-ML-Assignment-2

## 12. Conclusion

This project demonstrates the implementation and comparison of five machine learning classification algorithms on the Adult Income dataset. Based on six evaluation metrics, Random Forest achieved the strongest overall performance and was selected as the final model for income classification.
