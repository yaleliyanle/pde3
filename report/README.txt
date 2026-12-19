Time stepping for heat diffusion on a rod and a plate
MTH321 Project 3

Reproduction
------------
Use a fresh Python 3.9 to 3.12 environment. The calculation was tested with
CPython 3.9.6. From the extracted folder install the four pinned packages.

    python3 -m pip install -r requirements.txt

Run the full numerical study with one command.

    python3 run.py

The program runs ten unit tests and rebuilds the CSV data, PDF plots and GIF
in results/. It validates the numerical decisions reported in the paper.
All data are generated from the model. The experiments require no course
server, external dataset, display or TeX installation. Use ordinary Python
with assertions enabled. On Windows the command can be invoked with py
instead of python3. The last few digits of direct solves can vary by platform.

Compile the paper with Tectonic from the same directory.

    tectonic report.tex

The included figures also allow direct compilation without rerunning Python.
XeLaTeX with a standard TeX Live installation is an alternative. Run it until
cross-references settle. The numerical tables in the paper are rounded from
the accompanying CSVs. If model parameters change, update the reported
values and the reference checks in run.py as well.

Code and results
----------------
rod.py contains the theta update, reusable tridiagonal factors, Rannacher
first-interval replacement and operation counts. Create a new Stepper for
each independent run. Continuing an existing instance preserves the step
number, so start-up occurs exactly once.

experiments.py produces the rod data. smooth.csv stores separated errors,
ftcs.csv the stability test and worksheet_early.csv, worksheet_history.csv
and worksheet_late.csv the signed early and matched-time records. Columns
minimum and maximum include the endpoints. pulse.csv compares the four
updates every 0.002. band.csv contains the norm on z > 2 and its R-CN bound.
step_orders.csv and series.csv check the jump convention and reference.
clock_audit.csv includes a deliberately time-shifted diagnostic column used
only in the appendix. cost.csv and pulse_cost.csv mark the passing choices
with selected=True. The work unit is scalar arithmetic in the numerical kernels.

fem.py assembles P1 matrices, advances the square-plate solution and generates
fem_heat.gif. fem_orders.csv stores energy, quadrature and convergence checks.
fem_transient.csv gives the stiff share of the squared gradient error.
fem_mode.csv tracks a unit generalised eigenvector, and fem_peaks.csv records
the location of the hot spot. Test files are self-contained. To run tests only,
use python3 -m unittest discover -v.

Authorship
----------
The AI transparency appendix describes the assistance used. The main TeX
file loads contributions.tex at the end when the team supplies that file.
The assessment rubric calls for a 200-word statement per member with actual
roles, work and commit evidence. Team names and personal records are absent
from the source materials. No individual achievements are attributed here.
