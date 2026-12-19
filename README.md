# Homework 3: Batch Gradient Descent and Learning Rate Analysis

This project implements **batch gradient descent** for linear regression from scratch
using NumPy. It compares how different learning rates (η) affect convergence speed
and stability.

## Overview

- Generates synthetic data from the model `y = 4 + 3x + ε`, where `ε ~ N(0, 1)`
- Fits a line `y = θ₀ + θ₁x` using batch gradient descent
- Trains with four learning rates: `0.001`, `0.01`, `0.1`, `1.0`
- Plots the MSE loss per iteration (log scale) for each learning rate

## Method

For `m` samples, design matrix `X` (with a bias column) and parameters `θ`:

- Prediction: `ŷ = Xθ`
- Loss: `J(θ) = (1 / 2m) · Σ (ŷ − y)²`
- Gradient: `∇J(θ) = (1 / m) · Xᵀ(ŷ − y)`
- Update: `θ ← θ − η · ∇J(θ)`

## Requirements

- Python 3.8+
- numpy
- matplotlib

```bash
pip install numpy matplotlib
```

## Usage

```bash
python homework3.py
```

Or open the notebook in Google Colab:
https://colab.research.google.com/drive/12iBS50W5F8YrHb4PV0mXIgKhL0yj55z4

## Code Structure

| Part | Description |
|------|-------------|
| Data generation | 100 points with `np.random.seed(42)`, then a bias column is added |
| `batch_gradient_descent(X, y, lr, n_iters)` | Returns the learned `theta` and the per-iteration loss history |
| Experiment loop | Runs GD for each learning rate for 100 iterations |
| Plot | Loss vs. iteration for every learning rate, log-scaled y-axis |

## Expected Results

| Learning rate | Behavior |
|---------------|----------|
| 0.001 | Very slow; loss barely decreases in 100 iterations |
| 0.01 | Steady but slow convergence |
| 0.1 | Fast, smooth convergence (best choice here) |
| 1.0 | Too large; updates overshoot and the loss oscillates or diverges |

The true parameters are `θ₀ = 4` and `θ₁ = 3`. A well-tuned run should land close to these.

## Key Takeaways

- A learning rate that is too small converges slowly and wastes iterations.
- A learning rate that is too large overshoots the minimum and can diverge.
- A moderate learning rate balances speed and stability.

## Notes

- `theta` is initialized randomly, so each learning rate starts from a different point. For a fairer comparison, reuse the same initial `theta` for all runs.
- Feature scaling would allow larger learning rates to work more reliably.
