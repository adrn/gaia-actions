#!/bin/zsh -l
#SBATCH -J actions
#SBATCH -o logs/actions.o%j
#SBATCH -e logs/actions.e%j
#SBATCH -N 12
#SBATCH -t 36:00:00
#SBATCH -p cca
# --constraint=rome

cd /mnt/ceph/users/apricewhelan/projects/gaia-actions

# zsh only reads .zshrc for interactive shells (-l doesn't change that)
source ~/.zshrc

# Defined in .zshrc. Loads python-mpi (Python + mpi4py built for the cluster) and
# must also load gsl (needed at runtime by gala's compiled extensions)
init_env_2026

# The venv is built on top of the module's Python so its mpi4py is visible. One-time
# setup on a login node, after init_env_2026 (and `uv sync` again after pulling):
#   uv venv --system-site-packages --python "$(which python)"
#   uv sync
# Ranks call the venv's python directly: `mpirun uv run` would sync on every rank.

date

# mpirun python compute_actions.py -v -f ~/data/GaiaEDR3/edr3-rv-good-plx-result.fits.gz --mpi

# 2022-06-09
# Generating EDR3 file for Jason Hunt
# mpirun python compute_actions_staeckel.py -f ~/data/GaiaEDR3/edr3-rv-good-plx-result.fits --mpi --potential=../potentials/MilkyWayPotential2022.yml

# 2022-08-19
# DR3
# NOTE: updated to integrate longer before computing ecc, peri, apo
# mpirun python compute_actions_staeckel.py -f ~/data/GaiaDR3/dr3-rv-good-plx.fits --mpi --potential=../potentials/MilkyWayPotential2022.yml --staeckel

# 2022-12-12
# 2023-02-27
# 2023-03-30
# mpirun python compute_actions.py -v --mpi --staeckel \
# -f ~/data/Gaia/DR3/dr3-rv-good-plx.fits \
# --id-col=source_id -p ../potentials/MilkyWayPotential2022.yml

# Vedant: DR3 Bailer-Jones distances (old galpy-based script; options since removed)
# mpirun python compute_actions.py -v --mpi --staeckel \
#     -f ../data/a23_tab2_bjcoords.h5 \
#     --id-col=source_id \
#     -p ../potentials/MilkyWayPotential2022.yml \
#     --dist-col=r_med_geo_kpc

# DR4: gala Staeckel fudge, MilkyWayPotential v2. Rerun without -o to resume.
# -m mpi4py.futures: rank 0 runs the script, all other ranks are pool workers.
mpirun .venv/bin/python -m mpi4py.futures scripts/compute_actions.py -v --mpi \
    -f "$HOME/data/Gaia/dr4/GaiaSourceWithRv/data/region=*/sector_*/*.parquet"

date
