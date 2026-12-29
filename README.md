# Online Shopper Purchase-Intention Prediction

Paper review project (Paper ID 144) on *Enhancing User Experience through Machine
Learning-Based Personalized Recommendation Systems: Behavior Data-Driven UI Design*
(Liu, Xu, Zhou, 2025, TechRxiv preprint, not peer reviewed),
https://doi.org/10.36227/techrxiv.173337559.97825928/v2

**By:** CH. Phaneendra Kumar (CH.SC.U4CSE24014)

## Scope
This code implements the paper's experiment: predicting whether a shopping session ends
in a purchase. It does not recommend individual products; such predictions could be one
input to a recommender.

## Method
1. Remove duplicate rows
2. Encode categorical columns
3. 80/20 stratified train-test split
4. SMOTE and random under-sampling on the training data only
5. Cost-sensitive decision tree (depth 4)

## Results (test set, seed 42)
| Metric | This code | Paper (approx.) |
|---|---|---|
| Accuracy | 0.877 | 0.62 |
| Precision | 0.576 | 0.25 |
| Recall | 0.809 | 0.73 |
| F1 | 0.673 | 0.37 |

This is an independent implementation. The paper does not give all its settings, so the
results are not a like-for-like comparison. Always predicting "no purchase" already
scores 0.844 accuracy, so look at precision, recall and F1 too.

![Confusion matrix](results/confusion_matrix.png)
![Feature importance](results/feature_importance.png)

## Run
    pip install -r requirements.txt
    python train.py

## Dataset
[Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q), Sakar and Kastro,
UCI Machine Learning Repository, CC BY 4.0.
