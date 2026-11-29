#!/bin/zsh -l
#SBATCH -J actions
#SBATCH -o logs/actions.o%j
#SBATCH -e logs/actions.e%j
#SBATCH -N 12
#SBATCH -t 24:00:00
#SBATCH -p cca
#SBATCH --constraint=rome
#SBATCH --ntasks-per-node=128
# NOTE: need to specify ntasks for srun

cd /mnt/ceph/users/apricewhelan/projects/gaia-actions/
source ~/.zshrc
source .venv/bin/activate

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

# Vedant: DR3 Bailer-Jones distances
# mpirun python compute_actions.py -v --mpi --staeckel \
#     -f ../data/a23_tab2_bjcoords.h5 \
#     --id-col=source_id \
#     -p ../potentials/MilkyWayPotential2022.yml \
#     --dist-col=r_med_geo_kpc

# 2026-07-24
# mpirun python -m mpi4py.futures compute_actions_agama.py -v --mpi \
#       -f ~/data/Gaia/DR3/dr3-rv-all-partial.fits \
#       --id-col=source_id \
#       --n-error-samples=16 \
#       -o

# DR4: gala Staeckel fudge, MilkyWayPotential v2. Rerun without -o to resume.
# -m mpi4py.futures: rank 0 runs the script, all other ranks are pool workers.
# srun, not mpirun: the openmpi-5.0.10 module doesn't put prted (the per-node daemon
# mpirun launches via srun) on PATH, so mpirun fails with "execve(): prted: No such
# file or directory". Direct launch over PMIx skips prted.
# Extra arguments are appended and override the options above (last one wins), e.g.
# for a quick test that doesn't write into the DR4 output directory:
#   sbatch -N 2 --ntasks-per-node=4 -t 00:20:00 run-rusty.sh \
#       -f ~/data/small-test.fits --cache-dir cache/test
srun --mpi=pmix .venv/bin/python -m mpi4py.futures scripts/compute_actions.py -v --mpi \
    -f "/mnt/ceph/users/gaia/dr4/GaiaSourceWithRv/data/region=*/sector_*/*.parquet" \
    --cache-dir cache/GaiaSourceWithRv "$@"

