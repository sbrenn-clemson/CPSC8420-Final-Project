import numpy as np
from sklearn.linear_model import QuantileRegressor


def Quantile_ADMM(A, y, tau, rho = 1.0, tol1 = 1e-5, tol2 = 1e-3, max_iterations = 100000):
    converged = False
    # Get the Dimensions of the Inputs and Features
    n, d = A.shape
    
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
        z = np.maximum(vk - (1 - tau) / rho, 0) + np.minimum(vk + tau / rho, 0)
        
        # Update mu
        mu = mu + (rho * (A @ theta - z - y))
        
        # Check for Convergence
        if np.linalg.norm(A @ theta - z - y) <= tol1:
            if np.linalg.norm(rho * A.T @ (z - z_old)) <= tol2:
                converged = True
                break
    
    #print("Primal residual:", np.linalg.norm(A @ theta - z - y))
    #print("Dual residual:", np.linalg.norm(rho * A.T @ (z - z_old)))
    return theta, num_iterations, converged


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
    
    
    taus = [0.01, 0.1, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
    for tau in taus:
        print("\n")
        A_std = (A - np.mean(A, axis = 0)) / np.std(A, axis = 0)
        A_std = np.column_stack((np.ones(A_std.shape[0]), A_std))
        theta, iterations, converged = Quantile_ADMM(A_std, y, tau)
        
        print("Iterations:", iterations)
        print("Converged:", converged)
        
        
        # Compare with Scikit-Learn
        model = QuantileRegressor(
            quantile=tau,
            alpha=0,
            fit_intercept=False,
            solver="highs"
        )
        
        model.fit(A_std, y)
        theta_sklearn = model.coef_
        
        # Calculate Quantile Regression Objectives
        residual_admm = y - A_std @ theta
        residual_sklearn = y - A_std @ theta_sklearn
        
        objective_admm = np.sum(np.maximum(tau * residual_admm, (tau - 1) * residual_admm))
        
        objective_sklearn = np.sum(np.maximum(tau * residual_sklearn, (tau - 1) * residual_sklearn))
        
        # Compare Results
        print(f"Tau = {tau}")
        print("ADMM Quantile objective:", objective_admm)
        print("Scikit-Learn Quantile objective:", objective_sklearn)
        print("Objective difference:", abs(objective_admm - objective_sklearn))
        print("Coefficient difference:", np.linalg.norm(theta - theta_sklearn))