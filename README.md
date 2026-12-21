# A linear model of stratified pit thermal energy storage for large-scale energy system optimisation

C. Schauß, A. Schledorn, B. Köppchen and T. Brown (2026)

- **Validation** — Follow the [validation instructions](validation/README.md) to
  reproduce the IEA Task 39 test case and the Dronninglund comparison.
- **German case study** — Download the [35 solved networks and solver logs
  from Zenodo](https://doi.org/10.5281/zenodo.25387136) or run the
  [PyPSA-DE](https://github.com/PyPSA/pypsa-de) workflow below.

## Software environment

From the repository root, use [Pixi](https://pixi.sh) to install and enter
the locked environment.

```sh
cd pypsa-de
pixi shell --frozen
```

The national runs require a Gurobi licence and a
[Copernicus Marine account](https://marine.copernicus.eu) for sea temperature
data. Sign in once from the Pixi shell.

```sh
copernicusmarine login
```

The workflow downloads the remaining [input data](pypsa-de/data/versions.csv).
The study used Linux, Gurobi 13.0.1 and 32 threads per solve. Peak memory
ranged from 79 to 182 GB per solve.

## Run the German case study

In the same shell, check the workflow. A fresh copy should list 35
`solve_sector_network_myopic` jobs. This check requires internet access.

```sh
snakemake solve_sector_networks \
  --configfile config/studies/layered_ptes/config.yaml -c1 -n
```

Run all scenarios with 32 cores.

```sh
snakemake solve_sector_networks \
  --configfile config/studies/layered_ptes/config.yaml -c32
```

On a cluster, replace `-c32` with `--profile <profile>`. To request the
280 GB per solve used in the study, add
`--set-resources solve_sector_network_myopic:mem_mb=280000`.

Snakemake runs the reference cases first and writes each solved network to
`results/layered_ptes/<run>/networks/base_s_29__none_2045.nc` in `pypsa-de/`.
The corresponding Zenodo file is `network_<run>.nc`.

The [study configuration](pypsa-de/config/studies/layered_ptes/) defines
seven runs for each maximum district heating forward temperature
(`T70`, `T80`, `T90`, `T100`, `T110`). For example, the main comparison
at 90 °C uses these runs.

| Run | Pit thermal energy storage |
|---|---|
| `NoPTES_T90` | None |
| `battery_b10_T90` | Temperature-agnostic |
| `unstrat_b10_T90` | Unstratified |
| `layered_sc_T90` | Layered |

## Licences and funding

The [validation code](LICENSE) is MIT-licensed. The model retains the
[PyPSA-DE and PyPSA-Eur licences](pypsa-de/LICENSES/). See the
[input data inventory](pypsa-de/doc/data_inventory.csv) and
[validation data sources](validation/README.md) for data licences.

Funded by the German Federal Ministry for Economic Affairs and Climate Action
(BMWK) through the project *SysGF*, grant no. 03EI1075B.
