
import numpy as np
import matplotlib.pyplot as plt

from HuberRegressionGradientDescent import HuberGD
from HuberRegressionIRLS import HuberIRLS
from LeastAbsoluteDeviations import LAD_ADMM
from LeastSquares import leastsquares, ridge


def generate_data(n, d, noise_std=1.0, out_perc=0.1, out_mag=10.0, seed=626):

    rng = np.random.default_rng(seed)

    # Generate the feature matrix
    A = rng.normal(0, 1, size=(n, d))

    # Generate the true coefficients
    theta_true = rng.normal(0, 1, size=d + 1)

    # Add an intercept column
    A = np.column_stack((np.ones(n), A))

    # Generate the target values with added noise
    y = A @ theta_true + rng.normal(0, noise_std, size=n)

    # Select indices to give the outliers
    num_outliers = int(n * out_perc)
    outlier_indices = rng.choice(n, size=num_outliers, replace=False)

    # Create Outliers
    for i in outlier_indices:
        y[i] += rng.choice([-1, 1]) * out_mag

    return A, y, theta_true, outlier_indices


def run_experiment(values, parameter, n=1000, d=10, noise_std=1.0, Delta=1.0, perc=0.1, mag=10.0, seed=626):

    results = {}

    for value in values:

        percentage = perc
        magnitude = mag

        if parameter == "percentage":
            percentage = value
        elif parameter == "magnitude":
            magnitude = value

        A, y, theta_true, outlier_indices = generate_data(n, d, noise_std, percentage, magnitude, seed)

        errors = test_methods(A, y, theta_true, Delta)

        for method, error in errors.items():
            if method not in results:
                results[method] = []

            results[method].append(error)

        print(f"Completed {parameter} = {value}")

    return results


def test_methods(A, y, theta_true, Delta=1.0):

    errors = {}

    # Least Squares
    theta_ls = leastsquares(A, y)
    errors["Least Squares"] = np.linalg.norm(theta_ls - theta_true)

    # Huber Gradient Descent
    deltas = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    for Delta in deltas:
        theta_huber, iterations, converged, _ = HuberGD(A, y, Delta)
        errors[f"Huber GD (Delta={Delta})"] = np.linalg.norm(theta_huber - theta_true)


    # LAD ADMM
    theta_lad, iterations, converged, _ = LAD_ADMM(A, y)
    errors["LAD ADMM"] = np.linalg.norm(theta_lad - theta_true)

    # Huber IRLS (add when implemented)
    for Delta in deltas:
        theta_huber_irls, iterations, converged, _ = HuberIRLS(A, y, Delta)
        errors[f"Huber IRLS (Delta={Delta})"] = np.linalg.norm(theta_huber_irls - theta_true)

    # Ridge Regression
    theta_ridge = ridge(A, y, 5.0)
    errors["Ridge"] = np.linalg.norm(theta_ridge - theta_true)

    return errors

def plot_results(values, results, xlabel, title):

    plt.figure(figsize=(9, 6))

    for method, errors in results.items():

        if method == "Least Squares":
            plt.plot(values, errors, "o-", label=method, linewidth=2.5, zorder=3)

        elif method == "Ridge":
            plt.plot(values, errors, "s--", label=method, linewidth=2, zorder=3)

        elif method.startswith("Huber GD"):
            plt.plot(values, errors, "o-", label=method, linewidth=2)

        elif method.startswith("Huber IRLS"):
            plt.plot(values, errors, "x--", label=method, linewidth=1.5, markersize=7)

        elif method == "LAD ADMM":
            plt.plot(values, errors, "d-", label=method, linewidth=2)

    plt.xlabel(xlabel)
    plt.ylabel("Coefficient Estimation Error")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()





if __name__ == "__main__":

    seeds = [42, 626, 2003, 123456789, 987654321]

    outlier_percentages = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    outlier_magnitudes = [0, 2, 5, 10, 20, 30, 40, 50]

    percentage_runs = []
    magnitude_runs = []

    for seed in seeds:
        print(f"Running experiments with seed {seed}")

        percentage_runs.append(run_experiment(outlier_percentages, "percentage", seed=seed))
        magnitude_runs.append(run_experiment(outlier_magnitudes, "magnitude", seed=seed))

    # Calculate the mean and standard deviation for each method
    percentage_results = {}
    magnitude_results = {}

    for method in percentage_runs[0]:
        errors = np.array([run[method] for run in percentage_runs])
        percentage_results[method] = np.mean(errors, axis=0)

    for method in magnitude_runs[0]:
        errors = np.array([run[method] for run in magnitude_runs])
        magnitude_results[method] = np.mean(errors, axis=0)

    # Plot the average estimation errors
    plot_results(outlier_percentages, percentage_results, "Outlier Percentage", "Estimation Error vs. Outlier Percentage")

    plot_results(outlier_magnitudes, magnitude_results, "Outlier Magnitude", "Estimation Error vs. Outlier Magnitude")
