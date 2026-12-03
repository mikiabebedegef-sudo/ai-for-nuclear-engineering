# Physics-Informed Neural Network

AI-assisted scientific computing portfolio of Miki Abebe Degef. A dimensionless Poisson equation benchmark, not an operational nuclear model.

![Actual browser interface](preview.png)

## Method
Solve -u'' = pi² sin(pi x), zero endpoint values. Exact u = sin(pi x). A 1–32–32–1 tanh network enforces boundary values with x(1−x). Train on physics residual only at 64 interior points; Adam (1000 steps) then L-BFGS. Evaluate on a separate 501-point grid. Compare with a second-order finite difference solution on 101 points.

![Actual numerical results](benchmark.png)

| Metric | Recorded value |
|---|---:|
| PINN RMSE | 4.32232e-07 |
| Maximum error | 8.09038e-07 |
| PDE residual RMS | 0.000469838 |
| Finite difference RMSE | 5.78714e-05 |

Run `python train.py` after installing the repository requirements. This writes `results.json` and `weights.pt`. Open `index.html` to explore the recorded run without a server; re-training does not automatically regenerate that embedded snapshot. Five numerical checks are asserted during training. One seed (42), single smooth benchmark; no runtime superiority or generalization claims.
