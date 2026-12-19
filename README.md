# Time stepping for heat diffusion on a rod and a plate

MTH321 Project 3 compares forward Euler with centered differences (FTCS), backward Euler and Crank–Nicolson for the heat equation. A one-dimensional rod illustrates the difference between stability and damping. A two-dimensional plate tests Crank–Nicolson with and without Rannacher start-up on a mesh of linear triangular finite elements.

## Project materials

| Document | PDF | LaTeX |
| --- | --- | --- |
| Report | [16 pages](report/report.pdf) | [Article](report/report.tex) |
| Presentation | [17 slides](heat_equation.pdf) | [Beamer](heat_equation.tex) |
| Chinese speaker notes | [5 pages](speaker_script.pdf) | [Notes](speaker_script.tex) |

The [plate animation](report/results/fem_heat.gif) shows the hot spot moving toward the center as the faster mode decays. The [results folder](report/results/) contains the numerical data and plots.

## Numerical experiments

On the rod, the experiments separate space and time errors, locate the FTCS stability threshold and compare operation counts at matched accuracy. A jump and a narrow pulse test how well each method damps high frequencies.

Rannacher start-up replaces the first Crank–Nicolson interval with two backward Euler half steps. Later steps use Crank–Nicolson at the original step size. In both tests the highest mode falls below the chosen tolerance after one interval. The norm of all modes with negative Crank–Nicolson gain first falls below the same tolerance after nine intervals.

On the plate, the experiments track temperature and gradient errors separately. A decomposition into generalized eigenmodes explains the unusually steep drop in gradient error on the first time refinement.

## Reproduction

The PDFs and their figures are included. To rebuild the documents with Tectonic, run these commands from the repository root.

```sh
tectonic heat_equation.tex
tectonic speaker_script.tex
(cd report && tectonic report.tex)
```

To repeat the numerical study, use Python 3.9–3.12 in a fresh environment. These commands regenerate the data and figures in place.

```sh
python3 -m pip install -r report/requirements.txt
python3 report/run.py
python3 reproduce.py
python3 slide_figures.py
```

The [study driver](report/run.py) runs ten tests, rebuilds the experiments and checks the numerical results. [reproduce.py](reproduce.py) generates the original rod plots and LaTeX constants. [slide_figures.py](slide_figures.py) creates the additional presentation figures. See the [experiment guide](report/README.txt) for the data columns, numerical checks and implementation details.
