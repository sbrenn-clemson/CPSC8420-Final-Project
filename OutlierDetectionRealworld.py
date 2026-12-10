
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from HuberRegressionGradientDescent import HuberGD
from HuberRegressionIRLS import HuberIRLS
from LeastAbsoluteDeviations import LAD_ADMM
from LeastSquares import leastsquares, ridge

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, SGDRegressor, QuantileRegressor, HuberRegressor

def run_experiment(A, y, seed=626):

    results = {}

    

    
    Atrain, Atest, ytrain, ytest = train_test_split(
        A, y, test_size=0.2, random_state=seed
    )

    # Calculate statistics using training data only
    mean = np.mean(Atrain, axis=0)
    std = np.std(Atrain, axis=0)
    y_mean = np.mean(ytrain, axis=0)
    y_std = np.std(ytrain, axis=0)

    # Standardize both datasets
    Atrain = (Atrain - mean) / std
    Atest = (Atest - mean) / std
    ytrain = (ytrain - y_mean) / y_std
    ytest = (ytest - y_mean) / y_std

    # Add intercept
    Atrain = np.column_stack((np.ones(Atrain.shape[0]), Atrain))
    Atest = np.column_stack((np.ones(Atest.shape[0]), Atest))


    print(f"Training shape: A={Atrain.shape}, y={ytrain.shape}")
    print(f"Testing shape:  A={Atest.shape}, y={ytest.shape}")

    errors = train_test_methods(Atrain, ytrain, Atest, ytest)

    for method, error in errors.items():
        if method not in results:
            results[method] = []

        results[method].append(error)


    return results


def geterror(y1, y2):
    # mean squared error
    return np.mean((y1 - y2)**2)


def train_test_methods(Atrain, ytrain, Atest, ytest):
    # theta is predictions
    errors = {}

    # baseline of predicting mean
    pred_mean = np.full(len(ytest), np.mean(ytrain))
    errors["Mean Baseline"] = geterror(pred_mean, ytest)
    

    # Least Squares
    theta_ls = leastsquares(Atrain, ytrain)
    pred_ls = Atest @ theta_ls
    errors["Least Squares"] = geterror(pred_ls, ytest)
    # print("Done LS")

    # Huber Gradient Descent
    deltas = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    for Delta in deltas:
        theta_huberGD, iterations, converged, _ = HuberGD(Atrain, ytrain, Delta)
        pred_huberGD = Atest @ theta_huberGD

        errors[f"Huber GD (Delta={Delta})"] = geterror(pred_huberGD, ytest)
        # print(f"Done huber GD {Delta} in {iterations}")

    #sklearn huber
    for Delta in deltas:
        model_huber = SGDRegressor(
            loss="huber",
            epsilon=1.0,
            penalty=None,
            fit_intercept=False,
            max_iter=100000,
            tol=1e-6
        )
        model_huber.fit(Atrain, ytrain)
        pred_huber_sklearn = model_huber.predict(Atest)
        errors[f"Huber sklearn (Delta={Delta})"] = geterror(pred_huber_sklearn, ytest)
        # print(f"Done huber sklearn {Delta} in {iterations}")
        
    # for Delta in deltas:
    #     model = HuberRegressor(
    #         epsilon=Delta,
    #         alpha=0.0,
    #         fit_intercept=False,
    #         max_iter=1000
    #     )
    #     model.fit(Atrain, ytrain)
    #     pred = model.predict(Atest)
    #     errors[f"Huber sklearn 2 (Delta={Delta})"] = geterror(pred, ytest)


    # LAD ADMM
    theta_lad, iterations, converged, _ = LAD_ADMM(Atrain, ytrain)
    pred_lad = Atest @ theta_lad
    errors["LAD ADMM"] = geterror(pred_lad, ytest)
    # print("Done LAD ADMM")

    #sklearn LAD
    model_lad = QuantileRegressor(
        quantile=0.5,
        alpha=0,
        fit_intercept=False,
        solver="highs"
    )
    model_lad.fit(Atrain, ytrain)
    pred_lad_sklearn = model_lad.predict(Atest)
    errors["LAD sklearn"] = geterror(pred_lad_sklearn, ytest)
    # print("Done LAD sklearn")

    # Huber IRLS (add when implemented)
    for Delta in deltas:
        theta_huberIRLS, iterations, converged, _ = HuberIRLS(Atrain, ytrain, Delta)
        pred_huberIRLS = Atest @ theta_huberIRLS
        errors[f"Huber IRLS (Delta={Delta})"] = geterror(pred_huberIRLS, ytest)
        # print(f"Done huber IRLS {Delta} in {iterations}")

    # Ridge Regression
    theta_ridge = ridge(Atrain, ytrain, 5.0)
    pred_ridge = Atest @ theta_ridge
    errors["Ridge"] = geterror(pred_ridge, ytest)
    # print("Done ridge")

    #sklearn ridge
    model_ridge = Ridge(alpha=1.0)
    model_ridge.fit(Atrain, ytrain)
    pred_ridge_sklearn = model_ridge.predict(Atest)
    errors["Ridge sklearn"] = geterror(pred_ridge_sklearn, ytest)
    # print("Done ridge sklearn")

    return errors



def plot_results(values, results, xlabel, title):

    plt.figure(figsize=(9, 6))

    for method, errors in results.items():
        if method == "Least Squares":
            plt.plot(values, errors, "o--", label=method, linewidth=2.5, zorder=3)
        elif method == "Ridge":
            plt.plot(values, errors, "s-", label=method, linewidth=1.5, zorder=2)
        else:
            plt.plot(values, errors, "o-", label=method)

    plt.xlabel(xlabel)
    plt.ylabel("Mean Squared Prediction Error")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    ### Experiment 1: Evaluation on wine dataset
    print("=============== Red Wine Quality ===============")
    # Load the red wine quality dataset
    data = np.loadtxt("datasets/winequality-red.csv",
                        delimiter=";", skiprows=1)

    # Separate features and target values
    Awine = data[:, :-1]
    ywine = data[:, -1]

    # Print dataset information
    print("Feature matrix shape: ", Awine.shape)
    print("Target vector shape:  ", ywine.shape)

    
    percentage_results = run_experiment(Awine, ywine)
    for key, value in percentage_results.items():
        print(f"{key}: {value[0].item()}")


    ### Experiment 2: Evaluation on walmart sales dataset
    print("================ Walmart Sales ================")
    df = pd.read_csv("datasets/Walmart_Sales.csv", delimiter=',')
    # print(df)

    # convert dates to number of weeks since jan 1 2000
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    reference_date = pd.Timestamp("2000-01-01")
    df["Date"] = (df["Date"] - reference_date).dt.days / 7
    data = df.to_numpy(dtype=float)

    # Separate features and target values
    Asales = np.delete(data, 2, axis=1)
    ysales = data[:, 2]

    # Print dataset information
    print("Feature matrix shape: ", Asales.shape)
    print("Target vector shape:  ", ysales.shape)

    percentage_results = run_experiment(Asales, ysales)
    for key, value in percentage_results.items():
        print(f"{key}: {value[0].item()}")
