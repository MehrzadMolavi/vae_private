import torch
import numpy as np
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.models.transforms import Normalize, Standardize
from botorch.acquisition import (
    ExpectedImprovement,
    UpperConfidenceBound,
    ProbabilityOfImprovement,
    LogExpectedImprovement,
    PosteriorMean,
)
from botorch.optim import optimize_acqf
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
import pandas as pd


class GenericBayesianOptimizer:
    """General Bayesian Optimization class for arbitrary datasets."""

    def __init__(self, grid_points, evaluate_fn, global_min_val=None, n_initial=10, seed=42):
        self.grid_points = grid_points
        self.evaluate_fn = evaluate_fn
        self.global_min_val = global_min_val
        self.n_initial = n_initial
        self.seed = seed
        self.dtype = torch.double

        self.bounds = torch.tensor(
            [
                [np.min(grid_points[:, 0]), np.min(grid_points[:, 1])],
                [np.max(grid_points[:, 0]), np.max(grid_points[:, 1])],
            ],
            dtype=self.dtype,
        )

        # Storage
        self.train_X_np = None
        self.train_Y_np = None
        self.sampled_pts = []
        self.errors = []
        self.stds = []
        self.iteration = 0

    def generate_initial_data(self, method="grid", grid_size_per_dim=10):
        """
        Generate initial training data.

        Args:
        - method: 'grid' or 'random'
        - grid_size_per_dim: number of grid points per dimension (only used if method='grid')
        """
        rng = np.random.default_rng(seed=self.seed)

        if method == "grid":
            # Generate evenly spaced points within self.bounds for each dimension
            q1 = np.linspace(self.bounds[0, 0].item(), self.bounds[1, 0].item(), grid_size_per_dim)
            q2 = np.linspace(self.bounds[0, 1].item(), self.bounds[1, 1].item(), grid_size_per_dim)
            mesh_q1, mesh_q2 = np.meshgrid(q1, q2)
            grid_points = np.vstack([mesh_q1.ravel(), mesh_q2.ravel()]).T

            # If n_initial >= total grid points, use entire grid
            if self.n_initial >= grid_points.shape[0]:
                selected_points = grid_points
            else:
                # Sample n_initial points uniformly from the grid without replacement
                indices = rng.choice(grid_points.shape[0], self.n_initial, replace=False)
                selected_points = grid_points[indices]

        elif method == "random":
            # Uniform random sampling within bounds
            dim = self.bounds.shape[1]
            lower = self.bounds[0].numpy()
            upper = self.bounds[1].numpy()
            selected_points = rng.uniform(low=lower, high=upper, size=(self.n_initial, dim))
        else:
            raise ValueError(f"Unknown initialization method: {method}")

        # Evaluate selected points
        evals = self.evaluate_fn(selected_points).reshape(-1, 1)

        self.train_X_np = selected_points.copy()
        self.train_Y_np = evals.copy()
        self.sampled_pts = [self.train_X_np.copy()]

        if self.global_min_val is not None:
            initial_error = float(np.abs(self.train_Y_np.min() - self.global_min_val))
        else:
            initial_error = None
        self.errors = [initial_error]
        self.stds = []
        self.iteration = 0

        print("Initial training data (X):")
        print(pd.DataFrame(self.train_X_np).to_string(index=False))
        print("\nInitial training targets (Y):")
        print(pd.DataFrame(self.train_Y_np, columns=["Evaluation"]).to_string(index=False))
        return self.train_X_np, self.train_Y_np

    def create_model(self):
        """Create and fit the GP model."""
        train_X = torch.tensor(self.train_X_np, dtype=self.dtype)
        train_Y = torch.tensor(self.train_Y_np, dtype=self.dtype)

        model = SingleTaskGP(
            train_X,
            train_Y,
            input_transform=Normalize(d=train_X.shape[1]),
            outcome_transform=Standardize(m=1),
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model

    def create_acquisition_function(self, model, train_Y, acquisition_type="EI"):
        """Create specified acquisition function."""
        train_Y_tensor = torch.tensor(train_Y, dtype=self.dtype)

        if acquisition_type == "EI":
            return ExpectedImprovement(model=model, best_f=train_Y_tensor.max())
        elif acquisition_type == "UCB":
            return UpperConfidenceBound(model=model, beta=40)
        elif acquisition_type == "PI":
            return ProbabilityOfImprovement(model=model, best_f=train_Y_tensor.max())
        elif acquisition_type == "LogEI":
            return LogExpectedImprovement(model=model, best_f=train_Y_tensor.max())
        elif acquisition_type == "PM":
            return PosteriorMean(model=model)
        else:
            raise ValueError(f"Unknown acquisition function: {acquisition_type}")

    def optimize_acquisition(self, acquisition_function):
        """Optimize the acquisition function to get next point."""
        new_X, _ = optimize_acqf(
            acquisition_function, bounds=self.bounds, q=1, num_restarts=10, raw_samples=128
        )
        return new_X

    def evaluate_point(self, new_X):
        """Evaluate a new point and return its value."""
        new_X_np = new_X.detach().numpy()
        new_Y_np = self.evaluate_fn(new_X_np).reshape(-1, 1)
        return new_X_np, new_Y_np

    def update_data(self, new_X_np, new_Y_np, model, new_X):
        """Update training data and tracking metrics."""
        self.train_X_np = np.vstack([self.train_X_np, new_X_np])
        self.train_Y_np = np.vstack([self.train_Y_np, new_Y_np])
        self.sampled_pts.append(new_X_np)

        if self.global_min_val is not None:
            error = float(np.abs(new_Y_np[0, 0] - self.global_min_val))
        else:
            error = None
        self.errors.append(error)

        sigma = model.posterior(new_X).variance.sqrt().detach().numpy()
        self.stds.append(float(sigma[0, 0]))
        self.iteration += 1

        return error

    def run_single_iteration(self, acquisition_type="EI"):
        """Run a single BO iteration."""
        model = self.create_model()
        acqf = self.create_acquisition_function(model, self.train_Y_np, acquisition_type)
        new_X = self.optimize_acquisition(acqf)
        new_X_np, new_Y_np = self.evaluate_point(new_X)
        error = self.update_data(new_X_np, new_Y_np, model, new_X)
        return error

    def optimize(self, threshold=1e-2, max_iterations=500, acquisition_type="EI", verbose=True):
        """Run full optimization loop."""
        if self.train_X_np is None:
            self.generate_initial_data(method="grid")
            if verbose and self.errors[0] is not None:
                print(f"Initial error: {self.errors[0]:.2e}")

        while self.errors[-1] is None or self.errors[-1] > threshold:
            if self.iteration >= max_iterations:
                if verbose:
                    print(f"Reached maximum iterations ({max_iterations}). Stopping optimization.")
                break
            error = self.run_single_iteration(acquisition_type)
            if verbose and self.iteration % 10 == 0:
                print(f"Iteration {self.iteration}: Error = {error:.2e}")

        if verbose:
            print(f"Optimization finished after {self.iteration} iterations")
            if self.errors[-1] is not None:
                print(f"Final error: {self.errors[-1]:.2e}")
        return self.get_results()

    def get_results(self):
        """Return optimization results as dictionary."""
        return {
            "sampled_points": self.sampled_pts,
            "errors": self.errors,
            "stds": self.stds,
            "final_error": self.errors[-1] if self.errors else None,
            "iterations": self.iteration,
            "train_X": self.train_X_np,
            "train_Y": self.train_Y_np,
        }


class BOVisualizer:
    """Visualization utilities for Bayesian Optimization results."""

    @staticmethod
    def plot_results(optimizer, figsize=(12, 5)):
        """Plot convergence and model uncertainty."""
        if not optimizer.sampled_pts:
            print("No results to plot. Run optimization first.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        ax1.semilogy(optimizer.errors, "b-", linewidth=2)
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Error (log scale)")
        ax1.set_title("Convergence")
        ax1.grid(True, alpha=0.3)

        if optimizer.stds:
            ax2.plot(optimizer.stds, "r-", linewidth=2)
            ax2.set_xlabel("Iteration (excluding initial)")
            ax2.set_ylabel("Standard Deviation")
            ax2.set_title("Model Uncertainty")
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
        return fig

    @staticmethod
    def plot_sampling_and_final_function(optimizer, true_function=None, figsize=(10, 4)):
        """
        Plot sampling progress and final model prediction side by side.

        Args:
        - optimizer: GenericBayesianOptimizer instance
        - true_function: callable evaluating (N,2) -> (N,) for true background contours
        - figsize: tuple for figure size
        """
        if not optimizer.sampled_pts:
            print("No results to plot. Run optimization first.")
            return

        sampled_array = np.vstack(optimizer.sampled_pts)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # --- Left: Sampling Progress ---
        if true_function is not None:
            grid_vals = true_function(optimizer.grid_points)
            tcf1 = ax1.tricontourf(
                optimizer.grid_points[:, 0],
                optimizer.grid_points[:, 1],
                grid_vals,
                levels=100,
                cmap="viridis",
            )
            fig.colorbar(tcf1, ax=ax1, label="True Function Value")

        for i, pt in enumerate(sampled_array[: optimizer.n_initial]):
            ax1.scatter(pt[0], pt[1], color="cyan", edgecolor="black", s=40)
        for i, pt in enumerate(sampled_array[optimizer.n_initial :], start=optimizer.n_initial):
            ax1.scatter(pt[0], pt[1], color="white", edgecolor="black", s=40)
            ax1.text(pt[0] + 0.05, pt[1] + 0.05, str(i), fontsize=7, color="black")

        ax1.set_xlabel("q1")
        ax1.set_ylabel("q2")
        ax1.set_title("Sampling Progress")
        ax1.set_xlim(np.min(optimizer.grid_points[:, 0]), np.max(optimizer.grid_points[:, 0]))
        ax1.set_ylim(np.min(optimizer.grid_points[:, 1]), np.max(optimizer.grid_points[:, 1]))
        ax1.grid(False)

        # --- Right: Final Model Prediction ---
        grid_points = optimizer.grid_points
        grid_torch = torch.tensor(grid_points, dtype=optimizer.dtype)
        model = optimizer.create_model()
        with torch.no_grad():
            posterior = model.posterior(grid_torch)
            mean = posterior.mean.cpu().numpy().flatten()

        # Negate mean if your evaluation function negates values
        mean = mean

        tcf2 = ax2.tricontourf(
            grid_points[:, 0], grid_points[:, 1], mean, levels=100, cmap="viridis"
        )
        fig.colorbar(tcf2, ax=ax2, label="Predicted Value")

        for i, pt in enumerate(sampled_array[: optimizer.n_initial]):
            ax2.scatter(pt[0], pt[1], color="cyan", edgecolor="black", s=40)
        for i, pt in enumerate(sampled_array[optimizer.n_initial :], start=optimizer.n_initial):
            ax2.scatter(pt[0], pt[1], color="white", edgecolor="black", s=40)
            ax2.text(pt[0] + 0.05, pt[1] + 0.05, str(i), fontsize=7, color="black")

        ax2.set_xlabel("q1")
        ax2.set_ylabel("q2")
        ax2.set_title("Final Model Prediction")
        ax2.set_xlim(np.min(optimizer.grid_points[:, 0]), np.max(optimizer.grid_points[:, 0]))
        ax2.set_ylim(np.min(optimizer.grid_points[:, 1]), np.max(optimizer.grid_points[:, 1]))
        ax2.grid(False)

        plt.tight_layout()
        return fig
