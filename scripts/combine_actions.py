"""Combine the per-file outputs of compute_actions.py (e.g. one per DR4 fragment) into
one HDF5 file of virtual datasets: same columns, rows of all fragments concatenated in
sorted path order. No data are copied, so it takes seconds and stays current if the
fragments are rerun/resumed (rows not yet processed have flags == -1). The fragments
are referenced by paths relative to the combined file, so move the directory as a whole.

    python combine_actions.py cache/GaiaSourceWithRv
    -> cache/GaiaSourceWithRv/GaiaSourceWithRv-actions.hdf5 (+ -actions-err.hdf5)

Each dataset's `.virtual_sources()` maps row ranges back to fragment files.
"""

import argparse
import os
import pathlib

import h5py


def combine(cache_dir, suffix):
    out = cache_dir / f"{cache_dir.name}{suffix}"
    files = sorted(p for p in cache_dir.rglob(f"*{suffix}") if p != out)
    if not files:
        return None

    lengths = []
    for path in files:
        with h5py.File(path, "r") as f:
            lengths.append(len(f["flags"]))

    with h5py.File(files[0], "r") as f0, h5py.File(out, "w") as f_out:
        f_out.attrs.update({k: v for k, v in f0.attrs.items() if k != "source_file"})
        for name, d0 in f0.items():
            tail = d0.shape[1:]
            layout = h5py.VirtualLayout(shape=(sum(lengths), *tail), dtype=d0.dtype)
            start = 0
            for path, n in zip(files, lengths):
                if n == 0:
                    continue
                rel = os.path.relpath(path, cache_dir)
                layout[start : start + n] = h5py.VirtualSource(rel, name, (n, *tail))
                start += n
            d = f_out.create_virtual_dataset(name, layout, fillvalue=d0.fillvalue)
            d.attrs.update(d0.attrs)
    return out, len(files), sum(lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cache_dir", type=pathlib.Path)
    args = parser.parse_args()

    for suffix in ["-actions.hdf5", "-actions-err.hdf5"]:
        if result := combine(args.cache_dir.resolve(), suffix):
            print("Wrote {} ({} files, {} rows)".format(*result))
