import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor

def HuberGD(A, y, Delta, tol = 1e-6, max_iterations = 100000):
    converged = False
    # Get the Dimensions of the Inputs and Features
    n, d = A.shape

    objective_history = []
    
    # Initialize the Update
    theta = np.zeros(d)
    
    # Set the Stepsize
    L = np.linalg.norm(A, 'fro')**2
    stepsize = 1 / L
    
    num_iterations = 0;
    for k in range (1, max_iterations + 1):
        num_iterations += 1;
        theta_old = theta.copy()
        # Compute the Gradient
        gradient = np.zeros(d)
        for i in range (0, n):
            a_i = A[i]
            r = a_i @ theta - y[i]
            if (abs(r) <= Delta):
                gradient = gradient + r * a_i
            else:
                gradient = gradient + Delta * np.sign(r) * a_i
        theta = theta - stepsize * gradient

        objective_history.append(huber_objective(theta, A, y, Delta))

        l2norm = np.linalg.norm(theta - theta_old, 2)
        if l2norm <= tol:
            converged = True
            break
    return theta, num_iterations, converged, objective_history

def huber_objective(theta, A, y, Delta=1.0):
    r = A @ theta - y
    return np.sum(np.where(
        np.abs(r) <= Delta,
        0.5 * r**2,
        Delta * np.abs(r) - 0.5 * Delta**2
    ))


if __name__ == "__main__":
    # Load the red wine quality dataset
    data = np.loadtxt("datasets/winequality-red.csv",
                      delimiter=";", skiprows=1)

    # Separate features and target values
    A = data[:, :-1]
    y = data[:, -1]
    
    # Set Seed for Reproducibility
    seed = 626
    
    # Print dataset information
    print("Feature matrix shape:", A.shape)
    print("Target vector shape:", y.shape)
    
    A_std = (A - np.mean(A, axis=0)) / np.std(A, axis=0)
    A_std = np.column_stack((np.ones(A_std.shape[0]), A_std))
    
    theta, iterations, converged, objective_history = HuberGD(A_std, y, 1)
    
    print("Theta:", theta)
    print("Iterations:", iterations)
    print("Converged:", converged)
    
    r = A_std @ theta - y
    
    model = SGDRegressor(
        loss="huber",
        epsilon=1.0,
        penalty=None,
        fit_intercept=False,
        max_iter=100000,
        tol=1e-6,
        random_state = seed
    )

    model.fit(A_std, y)
    
    theta_sklearn = model.coef_
    
    print("Our theta:", theta)
    print("Sklearn theta:", theta_sklearn)
    print("Coefficient difference:", np.linalg.norm(theta - theta_sklearn))
    print("Our objective:", huber_objective(theta, A_std, y))
    print("Sklearn objective:", huber_objective(theta_sklearn, A_std, y))
    
    # objective vs iteration plot
    plt.plot(range(1, len(objective_history) + 1), objective_history)
    plt.xlabel("Iteration")
    plt.ylabel("Huber Objective")
    plt.title("Huber Gradient Descent Objective vs. Iteration")
    plt.grid(True)
    plt.show()