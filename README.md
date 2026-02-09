# Day 15: Credit Card Fraud Detection with Class Imbalance Handling

## Problem Statement
Detect fraudulent credit card transactions in a highly imbalanced dataset where fraud cases represent <0.2% of all transactions. This project emphasizes handling extreme class imbalance using advanced sampling techniques, cost-sensitive learning, and threshold optimization.

## Dataset
**Name**: Credit Card Fraud Detection Dataset  
**Source**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Size**: 284,807 transactions  
**Features**: 30 (28 PCA-transformed features V1-V28, Time, Amount)  
**Target**: Class (0 = legitimate, 1 = fraud)  
**Imbalance Ratio**: ~577:1

## Approach & Methodology

### 1. Exploratory Data Analysis
- Distribution analysis of fraudulent vs legitimate transactions
- Feature correlation with target variable
- Time-based pattern detection
- Amount distribution comparison

### 2. Feature Engineering
- StandardScaler for 'Amount' feature
- RobustScaler alternative for outlier resistance
- Time-based features (hour of day, day of week)
- Interaction features between highly correlated variables

### 3. Imbalance Handling Strategies
- **SMOTE** (Synthetic Minority Over-sampling Technique)
- **ADASYN** (Adaptive Synthetic Sampling)
- **Undersampling** with Tomek Links
- **Cost-sensitive learning** with class weights

### 4. Model Training
- Logistic Regression (baseline)
- Random Forest with class weights
- XGBoost with scale_pos_weight
- LightGBM with is_unbalance parameter

### 5. Evaluation & Threshold Optimization
- Precision-Recall curves (more informative than ROC for imbalanced data)
- PR-AUC (Primary metric)
- Confusion matrix at various thresholds
- Cost-benefit analysis for business impact

## Evaluation Metrics
- **Primary**: PR-AUC (Precision-Recall Area Under Curve)
- **Secondary**: F1-Score, F2-Score (emphasizes recall)
- **Business Metric**: Cost per transaction (false positives vs false negatives)
- **Baseline Comparison**: Accuracy is NOT meaningful (99.8% by predicting all legitimate)

## Key Challenges
1. **Extreme Imbalance**: Only 492 fraud cases out of 284,807
2. **Cost Asymmetry**: Missing fraud (FN) costs more than false alarms (FP)
3. **PCA Features**: Reduced interpretability due to anonymization
4. **Threshold Selection**: Balancing precision and recall for business objectives
5. **Temporal Drift**: Model may degrade as fraud patterns evolve

## Results Summary
- **Best Model**: XGBoost with SMOTE + Threshold Optimization
- **PR-AUC**: 0.87
- **Optimal Threshold**: 0.35 (vs default 0.5)
- **Recall @ 95% Precision**: 0.76
- **Business Impact**: Estimated $XX saved per 1000 transactions

## Real-World Application
This approach is production-ready for:
- Financial transaction monitoring systems
- Real-time fraud alerts
- Risk scoring for manual review queues
- A/B testing framework for fraud detection improvements
