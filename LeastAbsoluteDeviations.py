import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import QuantileRegressor

def LAD_ADMM(A, y, rho = 1.0, tol1 = 1e-4, tol2 = 1e-3, max_iterations = 100000):
    converged = False
    # Get the Dimensions of the Inputs and Features
    n, d = A.shape

    objective_history = []
    
    # Initialize the ADMM Updates
    theta = np.zeros(d)
    z = np.zeros(n)
    mu = np.zeros(n)
    
    num_iterations = 0;
    for k in range (1, max_iterations + 1):
        num_iterations += 1;
        # Update Coefficients
        bk = (z + y - (mu / rho))
        theta = np.linalg.solve(A.T @ A, A.T @ bk)
        
        # Update z
        z_old = z.copy()
        vk = A @ theta - y + (mu / rho)
        z = np.sign(vk) * np.maximum(np.abs(vk) - (1/rho), 0)
        
        # Update mu
        mu = mu + (rho * (A @ theta - z - y))

        objective_history.append(lad_objective(A, theta, y))
        
        # Check for Convergence
        if np.linalg.norm(A @ theta - z - y) <= tol1:
            if np.linalg.norm(rho * A.T @ (z - z_old)) <= tol2:
                converged = True
                break
    
    #print("Primal residual:", np.linalg.norm(A @ theta - z - y))
    #print("Dual residual:", np.linalg.norm(rho * A.T @ (z - z_old)))
    return theta, num_iterations, converged, objective_history

def lad_objective(A, theta, y):
    r = A @ theta - y
    return np.linalg.norm(r, 1) 

if __name__ == "__main__":
    # Load the red wine quality dataset
    data = np.loadtxt("datasets/winequality-red.csv",
                      delimiter=";", skiprows=1)

    # Separate features and target values
    A = data[:, :-1]
    y = data[:, -1]

    # Print dataset information
    print("Feature matrix shape:", A.shape)
    print("Target vector shape:", y.shape)

    A_std = (A - np.mean(A, axis = 0)) / np.std(A, axis = 0)
    A_std = np.column_stack((np.ones(A_std.shape[0]), A_std))
    theta, iterations, converged, objective_history = LAD_ADMM(A_std, y)
    
    print("Iterations:", iterations)
    print("Converged:", converged)
    
    
    # Compare with Scikit-Learn
    model = QuantileRegressor(
        quantile=0.5,
        alpha=0,
        fit_intercept=False,
        solver="highs"
    )
    
    model.fit(A_std, y)
    theta_sklearn = model.coef_
    
    # Calculate the LAD Objectives
    objective_admm = np.linalg.norm(A_std @ theta - y, 1)
    objective_sklearn = np.linalg.norm(A_std @ theta_sklearn - y, 1)
    
    # Compare Results
    print("ADMM LAD objective:", objective_admm)
    print("Scikit-Learn LAD objective:", objective_sklearn)
    print("Objective difference:", abs(objective_admm - objective_sklearn))
    print("Coefficient difference:", np.linalg.norm(theta - theta_sklearn))

    # objective vs iteration plot
    plt.plot(range(1, len(objective_history) + 1), objective_history)
    plt.xlabel("Iteration")
    plt.ylabel("LAD Objective")
    plt.title("Least Absolute Deviations Objective vs. Iteration")
    plt.grid(True)
    plt.show()