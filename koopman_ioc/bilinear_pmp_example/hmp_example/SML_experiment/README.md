# TurtleBot3 prediction figures

Open `compare_predictors.py` in VS Code and press **Run Python File** with NumPy and
Matplotlib installed. Paths resolve from the script. It saves results before opening
the plot windows. Set `SHOW_FIGURES = False` for file-only runs. Run
`test_compare_predictors.py` to check the reference results and rollout indexing.

Each run replaces the following files in the local, Git-ignored `prediction_results/`
directory. Figures come in vector PDF and 300 dpi PNG.

- **horizons** shows pooled position and wrapped heading RMSE at 1–200 samples.
- **paths** shows one four-second prediction from the initial pose of each test
  recording. Each panel subtracts the starting position without rotating the axes.
- **turn** shows the recorded yaw command, heading and instantaneous position
  error for the largest initial four-second heading span (trial 28).
- **metrics.csv** contains every horizon by trial and pooled across trials.
- **summary.csv** gives pooled results at 0.5, 1, 2 and 4 seconds and a separate
  two-second check using non-overlapping input windows starting at sample zero.

## Interpretation

This evaluates dynamics under recorded controls. The original `SML_experiment.py`
uses a different split and optimizes controls. These metrics cannot establish
operator cost recovery or future command prediction.

Use up to 500 rows per file from `data50hz_trimmed/test0.csv` through `test47.csv`
without padding. Hold out 26, 28, 39 and 46. Fit 20,433 within-trial transitions
by least squares with z = [1, x, y, heading, cos(heading), sin(heading)].
Bilinear EDMDc uses [z, v z, w z] and linear EDMDc uses [z, v, w]. Both propagate
the full lifted state without measurement updates or re-lifting. The unicycle
uses forward Euler. Heading is raw during fitting and errors wrap to ±180°.

At horizon h each trial of length N contributes N − h starts. Pool squared
endpoint errors across starts before taking the square root. Position uses
Euclidean distance. The 1,514 overlapping two-second windows come from four trials
and are statistically dependent. Repeated poses can affect short horizons.
The CSV files lack timestamps. Verify the nominal 50 Hz rate and units
(m, rad, m/s, rad/s) against acquisition records before publication.
