# CPSC8420-Final-Project

Contains all code used in the creation of the report data and plots. 

## Programs
There are 6 runnable code files and 1 support file
### OutlierDetectionSynthetic.py
Generates a synthetic dataset with varying outlier percent and magnitude, then tests the models on the dataset and creates plots of the results
Uses huber regression with GD and IRLS, LAD, and least squares programs for their implementations. 
### OutlierDetectionRealworld.py
Uses the red wine and walmart sales datasets in the datasets folder and evaluates all created methods against the sklearn model equivalents
Uses huber regression with GD and IRLS, LAD, and least squares programs for their implementations. 
### HuberRegressionGradientDescent.py
Implements Huber regression via gradient descent. Compares the output coefficients against sklearn's implementation. Creates the objective vs iteration plot. 
### HuberRegressionIRLS.py
Implements Huber regression via iteratively reweighted least squares. Compares the output coefficients against sklearn's implementation. Creates the objective vs iteration plot
### LeastAbsoluteDeviations.py
Implements Alternating Direction Method of Multipliers to solve Least Absolute Deviations regression. Compares the output coefficients against sklearn's implementation. Creates the objective vs iteration plot
### QuantileRegression.py
Implements Alternating Direction Method of Multipliers to solve quantile regression. Compares the output coefficients against sklearn's implementation. This is not used for the outlier detection programs. 
## Support program files
### LeastSquares.py
Contains Ridge and Least Squares implementation for the outlier detection programs

## Datasets
There are 3 datasets, of which 2 are used
### datasets/Walmart_Sales.csv
Dataset for modelling sales data for different weeks and walmart store locations. Retrieved from https://www.kaggle.com/datasets/mikhail1681/walmart-sales
### datasets/winequality-red.csv
Dataset for modelling the quality of wine from various different attributes. Retrieved from https://archive.ics.uci.edu/dataset/186/wine+quality
### datasets/winequality-white.csv
Unused. Retrieved from https://archive.ics.uci.edu/dataset/186/wine+quality

## Derivations
On-paper derivations of the algorithms used, labelled as named. 