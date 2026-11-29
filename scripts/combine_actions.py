"""Combine the per-file outputs of compute_actions.py (e.g. one per DR4 fragment) into
one standalone HDF5 file: same columns, units, and metadata, with the rows of all
fragments copied in sorted path order. Copies one fragment at a time, so memory use is
one fragment's worth. Run it after the job finishes: unprocessed rows (flags == -1)
are copied as they are, and the count is printed.

    python combine_actions.py cache/GaiaSourceWithRv
    -> cache/GaiaSourceWithRv/GaiaSourceWithRv-actions.hdf5 (+ -actions-err.hdf5)
"""

import argparse
import pathlib

import h5py
import numpy as np


def combine(cache_dir, suffix):
    out = cache_dir / f"{cache_dir.name}{suffix}"
    files = sorted(p for p in cache_dir.rglob(f"*{suffix}") if p != out)
    if not files:
        return None

    lengths = []
    for path in files:
        with h5py.File(path, "r") as f:
            lengths.append(len(f["flags"]))

    with h5py.File(out, "w") as f_out:
        with h5py.File(files[0], "r") as f0:
            f_out.attrs.update(
                {k: v for k, v in f0.attrs.items() if k != "source_file"}
            )
            for name, d0 in f0.items():
                d = f_out.create_dataset(
                    name,
                    shape=(sum(lengths), *d0.shape[1:]),
                    dtype=d0.dtype,
                    fillvalue=d0.fillvalue,
                )
                d.attrs.update(d0.attrs)

        start = n_todo = 0
        for i, (path, n) in enumerate(zip(files, lengths)):
            with h5py.File(path, "r") as f:
                for name in f_out:
                    f_out[name][start : start + n] = f[name][:]
                flags = f["flags"][:]
            n_todo += np.sum((flags if flags.ndim == 1 else flags[:, 0]) == -1)
            start += n
            if (i + 1) % 100 == 0:
                print(f"  copied {i + 1}/{len(files)} files", flush=True)

    return out, len(files), start, n_todo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cache_dir", type=pathlib.Path)
    args = parser.parse_args()

    for suffix in ["-actions.hdf5", "-actions-err.hdf5"]:
        if result := combine(args.cache_dir.resolve(), suffix):
            print("Wrote {} ({} files, {} rows, {} unprocessed)".format(*result))
