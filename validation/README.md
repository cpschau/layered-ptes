# Validation of the layered pit thermal energy storage model

This directory contains the two validation cases in Section 3 of
[the article](../README.md) and Sections S2 to S4 of its supplementary material.

- **Task 39** compares the layered model with ten detailed models of pit
  thermal energy storage (PTES). The simulation follows the prescribed
  five-year charging and discharging schedule of test case PTES-1-C.
  The comparison uses the fifth year.
- **Dronninglund** compares a single-node PyPSA model of the district
  heating system with measurements from the Danish plant in 2014.
  The model in `src/layered_ptes/` optimises the operation of the solar
  collectors, pit, booster heat pump and backup boiler. Plant parameters
  and solver settings are in [the study configuration](config/dronninglund_2014.yaml).

## Software environment

Run the commands below from `validation/`. On 64-bit Linux, create the
environment for the Dronninglund results with Conda.

```sh
conda create --name layered-ptes --file environment-linux-64.txt
conda activate layered-ptes
```

The environment includes Python 3.13.12, PyPSA 1.0.6, NumPy 2.4.2,
Linopy 0.6.5, Gurobi 13.0.1 and HiGHS 1.13.1. The scripts load the model
from `src/`. The dependency list for other platforms is in
[`pyproject.toml`](pyproject.toml). The Task 39 calculations also run in
the [PyPSA-DE environment](../README.md#software-environment) used to
produce the article's Task 39 figures.

## Data

Download the [Dronninglund monitoring data](https://github.com/PitStorages/DronninglundData)
with the following command. The script checks the SHA-256 digest of the 2014
file and stores it in `data/external/dronninglund/`.

```sh
python scripts/fetch_dronninglund_data.py
```

For Task 39, download the **PTES-1-C** result files of Deliverable C3b from
the [International Energy Agency's Energy Storage Task 39 deliverables](https://iea-es.org/task-39/deliverables/).
Unpack the archive into `data/C3b/`, then extract the participant metadata,
hourly profiles and sensor weights into `data/task39_participants/`.

```sh
python scripts/extract_task39_participants.py --source data/C3b
```

The two hourly weather series in `data/` are ready to use.

- `ambient_dronninglund_2014.csv` contains hourly means of the on-site
  temperature (`temp_dry`) from [Sifnaios et al. (2023)](https://doi.org/10.1016/j.solener.2022.12.046).
  The [BSD 3-Clause licence](data/LICENSE-DronninglundData) applies.
- `solar_thermal_dronninglund_2014.csv` contains irradiance on a south-facing
  collector tilted at 35 degrees, calculated with atlite from
  [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47)
  at 57.17° N, 10.30° E. It contains modified Copernicus Climate Change
  Service information under the Creative Commons Attribution licence.

To rebuild the weather series, run `python scripts/build_solar_cutout.py`
after downloading the measurements and configuring credentials for the
Copernicus Climate Data Store in `~/.cdsapirc`.

## Reproducing the results

The first four commands write to `results/round_robin/`. Figure S2
uses both datasets. The Dronninglund optimisation writes to
`results/dronninglund/`.

| Article | Command | Output |
|---|---|---|
| Figure 2 | `python scripts/plot_task39_figure.py` | `task39.png` |
| Table S1 | `python scripts/task39_metrics.py` | `task39_metrics.csv` |
| Table S2 and Figure S3 | `python scripts/plot_round_robin_layers.py` | `layer_counts.csv`, `outlet.png` |
| Figure S2 and Section S2 | `python scripts/plot_loss_law.py` | `loss_law.png`, `measured_loss.json` and the Task 39 idle losses on screen |
| Table 1 and Figures 3 and S5 | `python scripts/run_dronninglund.py` | `metrics.json`, `thermocline.png`, `monthly_profiles.png` |

For Table S2, divide the energy and temperature errors in `layer_counts.csv`
by the usable capacity (9,126 MWh) and the temperature spread (60 K),
respectively, to obtain relative errors.

The two Dronninglund loss estimates in Figure S2 use the change in stored
energy and the net metered heat input. One uses cumulative plant meters
and temperature-dependent water properties from
[NISTIR 5078, Table 1](https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf).
The other uses the dataset's hourly net flows and constant water properties.

The optimisation fixes the initial layer volumes from the measured temperature
profile and the final stored energy at the last measured hour, 31 December
2014 at 22:00 UTC. The energy-to-power ratio of 150 hours limits total
charging and discharging flow to 400 m³/h. The comparison covers 4,910
hours from the first recorded flow. An hour counts as directly usable if
water reaches the forward temperature of 80 °C or above. We use the hottest
sensor in the upper half of the pit (8 to 16 m above the floor) and the
hottest occupied layer in the model. The code treats volumes up to
10⁻⁶ m³ as numerical residue.

The article uses Gurobi, which requires a licence. To run with the
open-source solver HiGHS, use `python scripts/run_dronninglund.py --highs`.
Both solvers give the same cost to the nearest euro. The dispatch can vary
at that cost. With HiGHS the stratification index is 184 K² versus 182 K²
with Gurobi, and the deviations in discharged heat and equivalent full
cycles are +4% versus +3%. Both commands write the same output paths.

Run `python -m pytest tests` after preparing the input data to check the
model constraints, the Task 39 integrator and participant data, and the
definition of directly usable hours.
