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
import matplotlib.animation as animation


class GenericBayesianOptimizer:
    """General Bayesian Optimization class for arbitrary datasets."""

    def __init__(self, grid_points, evaluate_fn, global_min_val=None, n_initial=10, seed=42):
        """
        Initialize Bayesian Optimizer.

        Args:
        - grid_points: Array of points defining the search space for visualization
        - evaluate_fn: Function to evaluate, takes (N,2) array returns (N,) array
        - global_min_val: Known global minimum value (optional, for error tracking)
        - n_initial: Number of initial exploration points
        - seed: Random seed for reproducibility
        """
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

    def generate_initial_data(self, method="grid", size=10):
        """
        Generate initial training data using grid or random sampling.

        Args:
        - method: 'grid' for uniform grid sampling, 'random' for random sampling
        - size: number of initial points to generate

        Returns:
        - train_X_np: Initial input points (size, 2)
        - train_Y_np: Initial function evaluations (size, 1)
        """
        self.n_initial = size
        if method == "grid":
            grid_size_per_dim = int(np.sqrt(size))
            # Generate evenly spaced points within self.bounds for each dimension
            print(self.bounds[0, 0].item(), self.bounds[1, 0].item())
            print(self.bounds[0, 1].item(), self.bounds[1, 1].item())
            q1 = np.linspace(self.bounds[0, 0].item(), self.bounds[1, 0].item(), grid_size_per_dim)
            q2 = np.linspace(self.bounds[0, 1].item(), self.bounds[1, 1].item(), grid_size_per_dim)
            mesh_q1, mesh_q2 = np.meshgrid(q1, q2)
            grid_points = np.vstack([mesh_q1.ravel(), mesh_q2.ravel()]).T
            selected_points = grid_points

        elif method == "random":
            rng = np.random.default_rng(seed=self.seed)
            # Uniform random sampling within bounds
            dim = self.bounds.shape[1]
            lower = self.bounds[0].numpy()
            upper = self.bounds[1].numpy()
            selected_points = rng.uniform(low=lower, high=upper, size=(size, dim))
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
        """
        Create and fit a Gaussian Process model to current training data.

        Returns:
        - model: Fitted SingleTaskGP model
        """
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
        """
        Create acquisition function for selecting next point to evaluate.

        Args:
        - model: Fitted GP model
        - train_Y: Current training targets
        - acquisition_type: Type of acquisition function
            - "EI": Expected Improvement
            - "UCB": Upper Confidence Bound
            - "PI": Probability of Improvement
            - "LogEI": Log Expected Improvement
            - "PM": Posterior Mean

        Returns:
        - acquisition function object
        """
        train_Y_tensor = torch.tensor(train_Y, dtype=self.dtype)

        if acquisition_type == "EI":
            return ExpectedImprovement(model=model, best_f=train_Y_tensor.min(), maximize=False)
        elif acquisition_type == "UCB":
            return UpperConfidenceBound(model=model, beta=40, maximize=False)
        elif acquisition_type == "PI":
            return ProbabilityOfImprovement(
                model=model, best_f=train_Y_tensor.min(), maximize=False
            )
        elif acquisition_type == "LogEI":
            return LogExpectedImprovement(model=model, best_f=train_Y_tensor.min(), maximize=False)
        elif acquisition_type == "PM":
            return PosteriorMean(model=model, maximize=False)
        else:
            raise ValueError(f"Unknown acquisition function: {acquisition_type}")

    def optimize_acquisition(self, acquisition_function):
        """
        Optimize acquisition function to find next point to evaluate.

        Args:
        - acquisition_function: Acquisition function to optimize

        Returns:
        - new_X: Next point to evaluate as torch tensor
        """
        new_X, _ = optimize_acqf(
            acquisition_function, bounds=self.bounds, q=1, num_restarts=10, raw_samples=128
        )
        return new_X

    def evaluate_point(self, new_X):
        """
        Evaluate objective function at new point.

        Args:
        - new_X: Point to evaluate as torch tensor

        Returns:
        - new_X_np: Point as numpy array
        - new_Y_np: Function evaluation as numpy array
        """
        new_X_np = new_X.detach().numpy()
        new_Y_np = self.evaluate_fn(new_X_np).reshape(-1, 1)
        return new_X_np, new_Y_np

    def update_data(self, new_X_np, new_Y_np, model, new_X):
        """
        Update training data and tracking metrics with new evaluation.

        Args:
        - new_X_np: New input point as numpy array
        - new_Y_np: New function evaluation as numpy array
        - model: Current GP model
        - new_X: New input point as torch tensor

        Returns:
        - error: Absolute error from global minimum (if known)
        - uncertainty: Model uncertainty (standard deviation) at the new point
        """
        self.train_X_np = np.vstack([self.train_X_np, new_X_np])
        self.train_Y_np = np.vstack([self.train_Y_np, new_Y_np])
        self.sampled_pts.append(new_X_np)

        if self.global_min_val is not None:
            error = float(np.abs(new_Y_np[0, 0] - self.global_min_val))
        else:
            error = None
        self.errors.append(error)

        # Calculate model uncertainty at the new point
        sigma = model.posterior(new_X).variance.sqrt().detach().numpy()
        uncertainty = float(sigma[0, 0])
        self.stds.append(uncertainty)
        self.iteration += 1

        return error, uncertainty

    def run_single_iteration(self, acquisition_type="EI"):
        """
        Run a single iteration of Bayesian optimization.

        Args:
        - acquisition_type: Type of acquisition function to use

        Returns:
        - error: Absolute error from global minimum (if known)
        """
        model = self.create_model()
        acqf = self.create_acquisition_function(model, self.train_Y_np, acquisition_type)
        new_X = self.optimize_acquisition(acqf)
        new_X_np, new_Y_np = self.evaluate_point(new_X)
        error = self.update_data(new_X_np, new_Y_np, model, new_X)
        return error

    def optimize(
        self,
        threshold_type="uncertainty",
        error_threshold=1e-2,
        uncertainty_threshold=0.1,
        uncertainty_window=5,
        max_iterations=500,
        acquisition_type="EI",
        verbose=True,
    ):
        """
        Run Bayesian optimization with average uncertainty-based stopping.

        The algorithm stops when ANY of these conditions are met:
        1. Maximum iterations reached
        2. Error threshold reached (if global minimum known)
        3. Average uncertainty over recent points drops below threshold

        Args:
        - error_threshold: Stop if absolute error drops below this (only if global_min_val provided)
        - uncertainty_threshold: Stop if average model uncertainty drops below this
        - uncertainty_window: Number of recent points to average uncertainty over
        - max_iterations: Maximum number of BO iterations to run
        - acquisition_type: Type of acquisition function ("EI", "UCB", "PI", "LogEI", "PM")
        - verbose: Whether to print progress information
        - threshold_type: "error" for error-based stopping, "uncertainty" for uncertainty-based stopping

        Returns:
        - results: Dictionary containing optimization results
        """
        if self.train_X_np is None:
            self.generate_initial_data(method="grid")
            if verbose and self.errors[0] is not None:
                print(f"Initial error: {self.errors[0]:.2e}")

        if verbose:
            print(f"\nStarting Bayesian Optimization:")
            print(f"- Error threshold: {error_threshold:.2e}")
            print(f"- Uncertainty threshold: {uncertainty_threshold:.2e}")
            print(f"- Uncertainty window: {uncertainty_window}")
            print(f"- Max iterations: {max_iterations}")
            print(f"- Acquisition function: {acquisition_type}\n")

        while True:
            # Check maximum iterations
            if self.iteration >= max_iterations:
                if verbose:
                    print(f"Reached maximum iterations ({max_iterations}). Stopping optimization.")
                break

            # Check error-based stopping (if global minimum is known)
            if (
                self.errors
                and self.errors[-1] is not None
                and self.errors[-1] <= error_threshold
                and threshold_type == "error"
            ):
                if verbose:
                    print(
                        f"Error threshold reached: {self.errors[-1]:.2e} <= {error_threshold:.2e}"
                    )
                break

            # Check average uncertainty-based stopping
            if len(self.stds) >= uncertainty_window and threshold_type == "uncertainty":
                recent_uncertainty = np.mean(self.stds[-uncertainty_window:])
                if recent_uncertainty <= uncertainty_threshold:
                    if verbose:
                        print(
                            f"Average uncertainty threshold reached: {recent_uncertainty:.2e} <= {uncertainty_threshold:.2e}"
                        )
                        print(
                            f"Recent {uncertainty_window} uncertainties: {[f'{u:.3f}' for u in self.stds[-uncertainty_window:]]}"
                        )
                    break

            # Run single iteration
            error, current_uncertainty = self.run_single_iteration(acquisition_type)

            # Print progress
            if verbose and (self.iteration % 10 == 0 or self.iteration <= 5):
                avg_uncertainty = (
                    np.mean(self.stds[-uncertainty_window:])
                    if len(self.stds) >= uncertainty_window
                    else "N/A"
                )
                avg_uncertainty_str = (
                    f"{avg_uncertainty:.3f}" if avg_uncertainty != "N/A" else "N/A"
                )
                uncertainty_str = f"{current_uncertainty:.3f}"
                error_str = f"{error:.2e}" if error is not None else "N/A"

                print(
                    f"Iteration {self.iteration:3d}: Error = {error_str}, "
                    f"Uncertainty = {uncertainty_str}, Avg Uncertainty = {avg_uncertainty_str}"
                )

        if verbose:
            print(f"\n=== Optimization Complete ===")
            print(f"Iterations completed: {self.iteration}")
            if self.errors[-1] is not None:
                print(f"Final error: {self.errors[-1]:.2e}")
            if self.stds:
                print(f"Final uncertainty: {self.stds[-1]:.3f}")
                if len(self.stds) >= uncertainty_window:
                    final_avg_uncertainty = np.mean(self.stds[-uncertainty_window:])
                    print(f"Final average uncertainty: {final_avg_uncertainty:.3f}")
            print(f"Best found value: {np.min(self.train_Y_np):.4f}")
            best_idx = np.argmin(self.train_Y_np)
            print(
                f"Best found point: [{self.train_X_np[best_idx, 0]:.4f}, {self.train_X_np[best_idx, 1]:.4f}]"
            )

        return self.get_results()

    def get_results(self):
        """
        Return comprehensive optimization results.

        Returns:
        - results: Dictionary containing optimization results
        """
        best_idx = np.argmin(self.train_Y_np)
        return {
            "sampled_points": self.sampled_pts,
            "errors": self.errors,
            "stds": self.stds,
            "final_error": self.errors[-1] if self.errors else None,
            "iterations": self.iteration,
            "train_X": self.train_X_np,
            "train_Y": self.train_Y_np,
            "best_value": float(np.min(self.train_Y_np)),
            "best_point": self.train_X_np[best_idx].copy(),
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

        # Create grid for contour plot using torch method
        x1 = torch.linspace(optimizer.bounds[0, 0], optimizer.bounds[1, 0], 50)
        x2 = torch.linspace(optimizer.bounds[0, 1], optimizer.bounds[1, 1], 50)
        X1, X2 = torch.meshgrid(x1, x2)
        grid = torch.stack([X1.reshape(-1), X2.reshape(-1)], dim=1)

        # --- Left: Sampling Progress ---
        if true_function is not None:
            # Evaluate true function on regular grid
            grid_vals = true_function(grid.numpy()).reshape(X1.shape)
            tcf1 = ax1.contourf(X1.numpy(), X2.numpy(), grid_vals, levels=100, cmap="viridis")
            fig.colorbar(tcf1, ax=ax1, label="True Function Value")

        ax1.set_xlabel("q1")
        ax1.set_ylabel("q2")
        ax1.set_title("Objective Function")
        ax1.set_xlim(optimizer.bounds[0, 0].item(), optimizer.bounds[1, 0].item())
        ax1.set_ylim(optimizer.bounds[0, 1].item(), optimizer.bounds[1, 1].item())
        ax1.grid(False)

        # --- Right: Final Model Prediction ---
        model = optimizer.create_model()
        with torch.no_grad():
            posterior = model.posterior(grid)
            mean = posterior.mean.reshape(X1.shape)

        tcf2 = ax2.contourf(X1.numpy(), X2.numpy(), mean.numpy(), levels=100, cmap="viridis")
        fig.colorbar(tcf2, ax=ax2, label="Predicted Value")

        for i, pt in enumerate(sampled_array[: optimizer.n_initial]):
            ax2.scatter(pt[0], pt[1], color="cyan", edgecolor="black", s=40)
        for i, pt in enumerate(sampled_array[optimizer.n_initial :], start=1):
            ax2.scatter(pt[0], pt[1], color="white", edgecolor="black", s=40)
            ax2.text(pt[0] + 0.05, pt[1] + 0.05, str(i), fontsize=7, color="black")
        final_point = sampled_array[-1]
        ax2.scatter(final_point[0], final_point[1], color="red", edgecolor="black", s=40)

        ax2.set_xlabel("q1")
        ax2.set_ylabel("q2")
        ax2.set_title("Surrogate Model Prediction")
        ax2.set_xlim(optimizer.bounds[0, 0].item(), optimizer.bounds[1, 0].item())
        ax2.set_ylim(optimizer.bounds[0, 1].item(), optimizer.bounds[1, 1].item())
        ax2.grid(False)

        plt.tight_layout()
        return fig

    @staticmethod
    def animate_sampling_progress(optimizer, interval=1000, figsize=(8, 6), save_path=None):
        """
        Create an animated visualization of the Bayesian optimization sampling progress.
        Shows evolving model predictions as new points are added.
        Initial points are shown all at once, then sequential BO points are animated.

        Args:
        - optimizer: GenericBayesianOptimizer instance
        - interval: milliseconds between frames
        - figsize: tuple for figure size
        - save_path: if provided, saves animation as gif to this path

        Returns:
        - anim: matplotlib animation object (keep reference to prevent garbage collection)
        """
        if not optimizer.sampled_pts:
            print("No results to animate. Run optimization first.")
            return None

        # Create grid for contour plot using torch method
        x1 = torch.linspace(optimizer.bounds[0, 0], optimizer.bounds[1, 0], 60)
        x2 = torch.linspace(optimizer.bounds[0, 1], optimizer.bounds[1, 1], 60)
        X1, X2 = torch.meshgrid(x1, x2)
        grid = torch.stack([X1.reshape(-1), X2.reshape(-1)], dim=1)

        # Prepare data
        sampled_array = np.vstack(optimizer.sampled_pts)

        # Calculate frames: 1 frame for initial points + 1 frame per BO iteration
        num_bo_points = len(sampled_array) - optimizer.n_initial
        total_frames = 1 + num_bo_points  # 1 for initial, then 1 per BO point

        # Setup figure
        fig, ax = plt.subplots(figsize=figsize)

        # Add colour bar
        model = optimizer.create_model()
        with torch.no_grad():
            posterior = model.posterior(grid)
            sample_mean = posterior.mean.reshape(X1.shape)

        sample_cs = ax.contourf(
            X1.numpy(), X2.numpy(), sample_mean.numpy(), levels=100, cmap="viridis", alpha=0.8
        )
        cbar = fig.colorbar(sample_cs, ax=ax, label="Predicted Value")
        ax.clear()  # Clear the sample plot

        def animate(frame):
            # Clear previous plot
            ax.clear()

            if frame == 0:
                # Frame 0: Show initial points and model trained on them
                current_X = sampled_array[: optimizer.n_initial]
                points_description = f"Initial {optimizer.n_initial} points"
            else:
                # Frame 1+: Show initial + (frame) BO points
                points_to_show = optimizer.n_initial + frame
                current_X = sampled_array[:points_to_show]
                points_description = f"Initial + {frame} BO point{'s' if frame > 1 else ''}"

            current_Y = optimizer.evaluate_fn(current_X).reshape(-1, 1)

            # Temporarily update optimizer's data to create model
            orig_X = optimizer.train_X_np.copy()
            orig_Y = optimizer.train_Y_np.copy()

            optimizer.train_X_np = current_X
            optimizer.train_Y_np = current_Y

            # Create model with current data
            model = optimizer.create_model()

            # Restore original data
            optimizer.train_X_np = orig_X
            optimizer.train_Y_np = orig_Y

            # Get prediction for current model using torch grid
            with torch.no_grad():
                posterior = model.posterior(grid)
                mean = posterior.mean.reshape(X1.shape)

            # Plot evolving contour
            ax.contourf(X1.numpy(), X2.numpy(), mean.numpy(), levels=100, cmap="viridis")

            # Always show all initial points (cyan)
            initial_pts = sampled_array[: optimizer.n_initial]
            ax.scatter(
                initial_pts[:, 0],
                initial_pts[:, 1],
                color="cyan",
                edgecolor="black",
                s=60,
                zorder=5,
            )

            # Show BO points up to current frame
            if frame > 0:
                bo_pts = current_X[optimizer.n_initial :]

                if len(bo_pts) > 0:
                    ax.scatter(
                        bo_pts[:, 0], bo_pts[:, 1], color="white", edgecolor="black", s=60, zorder=5
                    )

                    # Add numbers to BO points
                    for i, pt in enumerate(bo_pts):
                        ax.text(pt[0] + 0.05, pt[1] + 0.05, str(i + 1), fontsize=8, color="black")

                # Highlight most recent BO point
                current_pt = current_X[-1]
                ax.scatter(
                    current_pt[0], current_pt[1], color="red", edgecolor="black", s=80, zorder=6
                )

            # Set axis properties
            ax.set_xlabel("q1")
            ax.set_ylabel("q2")
            ax.set_title(f"Learning Progress - {points_description} ({len(current_X)} total)")
            ax.set_xlim(optimizer.bounds[0, 0].item(), optimizer.bounds[1, 0].item())
            ax.set_ylim(optimizer.bounds[0, 1].item(), optimizer.bounds[1, 1].item())
            ax.grid(False)

        # Create animation
        anim = animation.FuncAnimation(
            fig, animate, frames=total_frames, interval=interval, repeat=False
        )

        plt.tight_layout()

        # Save if path provided
        if save_path:
            print(f"Saving animation to {save_path}...")
            anim.save(save_path, writer="pillow", fps=1)
            print("Animation saved!")

        # Return animation object to keep it alive
        return anim
