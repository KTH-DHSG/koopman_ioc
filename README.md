# Koopman Inverse Optimal Control

This repository contains the code for learning system dynamics and cost functions from demonstrated trajectories. The current implementation is in [bilinear_pmp_example](koopman_ioc/bilinear_pmp_example). It learns a bilinear Koopman model and uses Pontryagin's minimum principle (PMP) to estimate the cost weights.

## Examples

* [example2.py](koopman_ioc/bilinear_pmp_example/example2.py) is the numerical example for a nonlinear system with two states.
* [hmp_example.py](koopman_ioc/bilinear_pmp_example/hmp_example/hmp_example.py) applies the method to human motion prediction with unicycle dynamics and obstacle avoidance.
* [SML_experiment](koopman_ioc/bilinear_pmp_example/hmp_example/SML_experiment) contains the TurtleBot3 recordings and experiments. Run `SML_experiment.py` for inverse optimal control or `compare_predictors.py` to compare bilinear EDMDc, linear EDMDc and the unicycle model using the recorded inputs.

See [Notes IOC.pdf](documentation/Notes%20IOC.pdf) for the bilinear PMP derivation (pp. 20–29) and the human motion prediction example (pp. 33–38).

## Running the examples

From the repository root, install the Python dependencies and run the numerical example.

```bash
python -m pip install casadi numpy scipy sympy matplotlib pandas scikit-learn tqdm
python koopman_ioc/bilinear_pmp_example/example2.py
```

For the TurtleBot3 prediction figures, only NumPy and Matplotlib are needed. Open `compare_predictors.py` in VS Code and press **Run Python File**, or run

```bash
python koopman_ioc/bilinear_pmp_example/hmp_example/SML_experiment/compare_predictors.py
```

The figures (PDF and PNG) and error metrics (CSV) are saved in `prediction_results/` next to the script.

## Earlier examples

[inverse_lqr](inverse_lqr) and [nonlinear_ioc](nonlinear_ioc) contain the linear and nonlinear IOC examples. Earlier Koopman formulations and forward control comparisons are in [koopman_ioc](koopman_ioc). The MATLAB examples use [CasADi](https://web.casadi.org/get/).

## License

The code is available under the [MIT License](LICENSE).
