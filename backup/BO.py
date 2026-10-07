import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.models.transforms import Normalize, Standardize
from botorch.models.transforms.input import Normalize
from botorch.acquisition import (
    ProbabilityOfImprovement,
    LogExpectedImprovement,
    UpperConfidenceBound,
)


class GPModelInitializer:
    """Handles dataset by converting X and Y into torch tensors to initilize a Gaussian Process model.
        Here is where you set whether the goal is to maximize or minimize the objective function.

    Parameters
    ----------
    X : np.ndarray, input features with the shape (n_samples, n_features)
    Y : np.ndarray, objective values with the shape (n_samples) or (n_samples, 1)
    """

    def __init__(self, X, Y, objective: str = "min"):

        if objective not in ["min", "max"]:
            raise ValueError("objective must be 'min' or 'max'")

        self.X = X
        self.Y = Y
        self.train_X = None
        self.train_Y = None
        self.gp_model = None
        self.objective = objective
        self.best_Y = None

    # Convert data into torch tensors
    def prepare_data(self):
        self.train_X = torch.tensor(self.X, dtype=torch.float64)
        self.train_Y = torch.tensor(self.Y, dtype=torch.float64)

        if self.train_Y.ndim == 1:
            self.train_Y = self.train_Y.unsqueeze(-1)

        self.best_Y = (
            torch.min(self.train_Y)
            if self.objective == "min"
            else torch.max(self.train_Y)
        )

        return self.train_X, self.train_Y, self.best_Y

    def initilize_model(self):
        self.gp_model = SingleTaskGP(
            self.train_X,
            self.Y,
            input_transform=Normalize(d=self.train_X.shape[-1]),
        )
        mll = ExactMarginalLogLikelihood(self.gp_model.likelihood, self.gp_model)
        fit_gpytorch_mll(mll)
        return self.gp_model


# may not be very helpful - may not keep
def choose_acquisition_function(
    model, best_f, objective, acq_func: str = "LogEI", beta=40
):
    # Let's you choose between the acquisition functions Log Expected Improvment or Upper Confidence Bound.

    objective = True if objective == "max" else False

    if acq_func == "LogEI":
        return LogExpectedImprovement(model=model, best_f=best_f, maximize=objective)

    elif acq_func == "UCB":
        return UpperConfidenceBound(model=model, beta=beta, maximize=objective)

    else:
        raise ValueError(f"Unknown acquisition type: {acq_func}")


def optimize_and_find_candidate(acq_func, bounds):
    candidate, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=bounds,
        q=1,
        num_restarts=200,
        raw_samples=512,
        options={"batch_limit": 5, "maxiter": 200},
    )
    return candidate


def plot_2d_progress(gp_model, train_X, train_Y, iteration, bounds):
    """Plot 2D optimization progress with GP prediction and uncertainty at each iteration."""

    plt.figure(figsize=(12, 5))

    # Create grid for contour plot
    x1 = torch.linspace(bounds[0, 0], bounds[1, 0], 50)
    x2 = torch.linspace(bounds[0, 1], bounds[1, 1], 50)
    X1, X2 = torch.meshgrid(x1, x2)
    grid = torch.stack([X1.reshape(-1), X2.reshape(-1)], dim=1)

    with torch.no_grad():
        posterior = gp_model.posterior(grid)
        mean = posterior.mean.reshape(X1.shape)
        std = posterior.variance.sqrt().reshape(X1.shape)

    # Plot contour of GP mean
    plt.subplot(1, 2, 1)
    cont = plt.contourf(
        X1.numpy(), X2.numpy(), mean.numpy(), levels=20, cmap=cm.viridis
    )
    plt.colorbar(cont, label="Predicted mean")
    plt.scatter(train_X[:, 0], train_X[:, 1], c="r", s=50, label="Evaluated points")
    plt.scatter(
        train_X[-1, 0], train_X[-1, 1], c="w", s=100, edgecolors="k", label="New point"
    )
    plt.title(f"GP Mean Surface\nIteration {iteration}")
    plt.xlabel("q1")
    plt.ylabel("q2")
    plt.legend()

    # Plot contour of GP uncertainty
    plt.subplot(1, 2, 2)
    cont = plt.contourf(X1.numpy(), X2.numpy(), std.numpy(), levels=20, cmap=cm.plasma)
    plt.colorbar(cont, label="Standard deviation")
    plt.scatter(train_X[:, 0], train_X[:, 1], c="r", s=50)
    plt.scatter(train_X[-1, 0], train_X[-1, 1], c="w", s=100, edgecolors="k")
    plt.title(f"Uncertainty Surface\nBest Y = {train_Y.min():.3f}")
    plt.xlabel("Values")

    plt.tight_layout()
    plt.show()
