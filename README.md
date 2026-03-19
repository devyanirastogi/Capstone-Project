# Art Preference Analysis & Predictive Modeling

## Overview

This project analyzes how individuals perceive and rate different types of art using statistical methods and machine learning models. The dataset consists of 300 participants who rated 91 artworks, along with additional variables such as energy perception, personality traits, and demographic information.

The goal is to identify patterns in art preferences and evaluate how well these preferences can be predicted using quantitative techniques.



## Key Objectives

* Compare preference ratings across classical, modern, and non-human (AI/animal-generated) art
* Examine differences in ratings across gender and art background
* Build regression models to predict art preferences
* Apply PCA to reduce dimensionality of psychological data
* Use clustering to identify structure in artwork ratings
* Develop a classification model to predict political orientation



## Methods and Techniques

### Statistical Analysis

* Mann–Whitney U tests for non-parametric comparisons
* Descriptive statistics including median, standard deviation, and standard error
* Hypothesis testing with a significance level of 0.05

### Machine Learning

* Linear regression (univariate and multivariate)
* Random forest classification
* K-means clustering
* Principal component analysis (PCA)

### Data Processing

* Removal of missing values through row-wise filtering
* Aggregation of features using mean ratings
* Standardization (z-scoring) for PCA



## Key Findings

### Art Type Preferences

Classical art is rated significantly higher than modern art. Modern art, in turn, is rated higher than non-human generated art.

### Demographic Insights

Women tend to give slightly higher ratings than men. There is no strong or consistent difference based on whether participants have an art background.

### Predictive Modeling

Energy ratings alone provide moderate predictive power for art preferences. Including demographic variables such as age and gender improves model performance by reducing prediction error.

### Psychological Factors

The first principal component of self-image explains a meaningful portion of variance and shows moderate predictive ability. Dark personality traits, however, have weak predictive value in this context.

### Clustering Results

K-means clustering identifies four distinct clusters of artworks based on energy and preference ratings, suggesting underlying structure in how art is perceived.

### Classification Task

A random forest model predicts political orientation with approximately 65 percent accuracy, indicating a modest relationship between preferences and political alignment.



## Model Performance Summary

* Energy-only regression model: RMSE ~0.64
* Regression with demographics: RMSE ~0.58
* Self-image PCA (first component): RMSE ~0.66
* Dark personality PCA (first three components): RMSE ~0.67
* Random forest classification accuracy: ~65%



## Skills Demonstrated

* Statistical hypothesis testing
* Data cleaning and preprocessing
* Feature engineering
* Supervised and unsupervised machine learning
* Dimensionality reduction
* Model evaluation and validation
* Data visualization



## Tech Stack

* Python
* NumPy and Pandas
* SciPy and StatsModels
* Scikit-learn
* Matplotlib



## How to Run

1. Update file paths for:

   * theData.csv
   * theArt.csv

2. Install dependencies:
   pip install numpy pandas matplotlib scipy scikit-learn statsmodels

3. Run the script:
   python project_script.py



## Future Improvements

* Use k-fold cross-validation for more robust evaluation
* Experiment with non-linear models such as gradient boosting or neural networks
* Improve missing data handling through imputation techniques
* Perform feature importance analysis for better interpretability
* Build an interactive dashboard for visualization


## Takeaway

This project demonstrates how statistical analysis and machine learning can be combined to study human preferences. It highlights that perceptual features such as energy ratings are meaningful predictors, while more abstract traits like personality have limited predictive strength in this setting.


