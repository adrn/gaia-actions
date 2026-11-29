# Gaia actions

Computes Staeckel-fudge actions, angles, and frequencies (with gala's
`find_actions_staeckel_fudge`, focal length from the median along each integrated
orbit) and orbit parameters for Gaia-like source tables:

```
cd scripts
python compute_actions.py -f <source.fits> [--n-error-samples N] [--seed S]
mpiexec -n <N> python -m mpi4py.futures compute_actions.py --mpi \
    -f "<dataset>/data/region=*/sector_*/*.parquet" ...
```

`-f` takes one or more files or glob patterns (quote them to keep the command line
short; `**` recurses) in any format `astropy.table.Table.read` understands (FITS,
HDF5, parquet, ...). Only the columns pyia needs are read. Each input file gets its
own `<name>-actions.hdf5` (and `-actions-err.hdf5` with error samples), where `<name>`
is the file name up to the first `.`, in a directory under `--cache-dir` (default
`cache/`) that mirrors the input's path below the common directory of all inputs (e.g.
`--cache-dir cache/GaiaSourceWithRv` gives `cache/GaiaSourceWithRv/region=0213/sector_001/`).
Column names default to Gaia `gaia_source` names (`source_id`, `parallax`,
`radial_velocity`, ...) and can be overridden with `--id-col`, `--dist-col`,
`--rv-col`, etc. Results are written after every `--batch-size` sources; rerunning
without `-o` resumes from unprocessed rows.

`python combine_actions.py cache/GaiaSourceWithRv` writes
`cache/GaiaSourceWithRv/GaiaSourceWithRv-actions.hdf5` (and `-actions-err.hdf5`):
every fragment's rows in one file, as HDF5 virtual datasets that point at the fragments
(nothing is copied, so keep the directory together).

gala must be built with GSL (e.g. `module load gsl` on the cluster before installing).
`mpi4py` is not a dependency: on the cluster, make the venv from the `python-mpi`
module's Python with `uv venv --system-site-packages --python "$(which python)"`, then
`uv sync` (see `mpi/run-rusty.sh`). There's deliberately no `.python-version` pin: with
one, `uv sync`/`uv run` would replace that venv and drop the system `mpi4py`.

## Output flag values

The `flags` column in the output files is a bitmask that encodes the processing status
for each source. A value of **0** means the source was processed successfully with no
issues.

| Value | Bit | Meaning |
|-------|-----|---------|
| `-1` | — | Source has not been processed yet |
| `0` | — | Success — no issues |
| `1` | 0 | Failed to compute valid Galactocentric positions/velocities (bad or non-finite `xyz`/`vxyz`) |
| `2` | 1 | Failed to compute actions/angles/frequencies via `gala.dynamics.find_actions_staeckel_fudge` |
| `4` | 2 | Failed to integrate the orbit |
| `8` | 3 | Failed to compute orbital parameters (`z_max`, `r_per`, `r_apo`, `ecc`) |
| `16` | 4 | Failed to compute energy (`E`) and angular momentum (`L`) |
