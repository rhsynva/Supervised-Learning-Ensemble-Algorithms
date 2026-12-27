# Heart Disease Classification: Supervised Learning and Ensemble Methods

Predicting the presence of heart disease with scikit-learn, comparing individual classifiers with ensemble methods.

## Dataset

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) (303 patients, 13 features), loaded with `ucimlrepo`. The original target (0–4) is converted to a binary label: 0 = no disease, 1 = disease.

## Workflow

1. **Exploration:** data types, summary statistics and missing values.
2. **Split:** stratified 80/20 train-test split (`random_state=42`).
3. **Preprocessing:** missing values in `ca` (median) and `thal` (mode) are filled using training data statistics. Categorical features are one-hot encoded and numeric features are standardized with a scaler fitted on the training set.
4. **Tuning:** `GridSearchCV` with 5-fold cross-validation for Logistic Regression, SVM, KNN, Decision Tree, Random Forest and Gradient Boosting.
5. **Ensembles:** soft Voting and Stacking (Logistic Regression meta-learner), both built on Logistic Regression, SVM, KNN and Decision Tree.
6. **Evaluation:** classification reports, confusion matrices, plots of KNN and tree-depth tuning, and a Decision Tree visualization.

## Results

Precision and recall refer to the disease class. The test set contains 61 patients.

| Model | CV accuracy | Test accuracy | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.847 | 0.87 | 0.83 | 0.89 |
| SVM (linear) | 0.851 | 0.87 | 0.83 | 0.89 |
| KNN (k=16) | 0.818 | 0.87 | 0.88 | 0.82 |
| Decision Tree | 0.793 | 0.80 | 0.77 | 0.82 |
| Random Forest | 0.834 | 0.90 | 0.89 | 0.89 |
| Gradient Boosting | 0.822 | 0.89 | 0.86 | 0.89 |
| Voting | – | 0.90 | 0.89 | 0.89 |
| Stacking | – | 0.90 | 0.89 | 0.89 |

## Conclusion

Random Forest, Voting and Stacking achieved the highest test accuracy. However, the differences are only a few patients, and SVM and Logistic Regression scored highest in cross-validation. Logistic Regression is therefore a strong, simple and interpretable choice.

## Limitations

- The dataset is small, so test results can change noticeably with a different split.
- Scaling and imputation are fitted on the whole training set before cross-validation. Using a scikit-learn `Pipeline` would fit them separately in each fold.
- This is an educational project, not a medical diagnostic tool.

## How to Run

```bash
pip install ucimlrepo numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Supervised_Learning_and_Ensemble_Algorithms.ipynb
```

## Technologies

Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn
2. NumPy: Leveraged for multidimensional matrix algebra, continuous vector transformations, and low-level numerical workflows.
3. Pandas: Applied for high-performance tabular data structures, data manipulation, and cleaning.
4. Scikit-learn: Utilized for foundational baseline algorithms, preprocessing transformers, and cross-validation splitting structures.
5. Matplotlib and Seaborn: Deployed for compiling feature correlation heatmaps, model decision boundaries, and evaluation matrix visualizations.

