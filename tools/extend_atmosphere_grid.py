#!/usr/bin/env python3
"""Extend an atmosphere grid to cooler stars with another grid's spectra, as one flux cube synthstar and MESA read.

    python tools/extend_atmosphere_grid.py BASE EXTRA OUT

BASE: a grid folder with flux_cube.bin and lookup_table.csv (MESA colors' / SED_Tools' format; e.g. Kurucz2003all).
EXTRA: a SED_Tools grid folder: lookup_table.csv (file name, teff, logg, meta, other columns) and its text spectra
(Angstrom, erg/s/cm2/A), e.g. bt-settl as `sed-tools grids --grids bt-settl` downloads it.
OUT: the new grid folder; point config.toml [colors] stellar_atm at it.

Taken from EXTRA: spectra cooler than BASE's coolest Teff, at one of BASE's [M/H] nodes, and with every other lookup
column the two tables share (e.g. alpha) at BASE's value. Each is averaged over the wavelength bin of each BASE
wavelength (flux-conserving), so the cube keeps BASE's wavelengths. The axes are the union; grid points without a
spectrum hold zeros, as in BASE. Nothing is rescaled. OUT/extend_atmosphere_grid.json records the inputs and rules.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

META_NAMES = ("meta", "metallicity", "feh", "[m/h]", "mh")


def lookup(folder):
    """Rows of a lookup_table.csv as dicts with lower-case keys; 'meta' whatever the [M/H] column is called."""
    lines = (Path(folder) / "lookup_table.csv").read_text().splitlines()
    names = [c.strip().lower() for c in lines[0].lstrip("#").split(",")]
    names = ["meta" if c in META_NAMES else c for c in names]
    return [dict(zip(names, (v.strip() for v in ln.split(",")))) for ln in lines[1:] if ln.strip() and ln[0] != "#"]


def read_cube(path):
    with open(path, "rb") as f:
        n = [int(x) for x in np.fromfile(f, np.int32, 4)]
        axes = [np.fromfile(f, np.float64, k) for k in n]
        return axes, np.fromfile(f, np.float64, int(np.prod(n))).reshape(n, order="F")


def bin_mean(w, f, nodes):
    """Mean of f over the bin around each node (edges halfway between nodes), from the running integral of f; zero
    where a bin is not covered by w."""
    edges = np.concatenate([[nodes[0]], 0.5 * (nodes[1:] + nodes[:-1]), [nodes[-1]]])
    run = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(w))])
    out = np.diff(np.interp(edges, w, run)) / np.diff(edges)
    return np.where((edges[:-1] >= w[0]) & (edges[1:] <= w[-1]), out, 0.0)


def extend(base, extra, out):
    (T, G, M, W), flux = read_cube(Path(base) / "flux_cube.bin")
    base_rows, extra_rows = lookup(base), lookup(extra)
    base_file, extra_file = next(iter(base_rows[0])), next(iter(extra_rows[0]))  # the first column names the file
    shared = set(base_rows[0]) & set(extra_rows[0]) - {"teff", "logg", "meta", base_file, extra_file}
    want = {c: float(base_rows[0][c]) for c in shared if len({r[c] for r in base_rows}) == 1}
    take = [r for r in extra_rows if float(r["teff"]) < T.min() and np.isclose(M, float(r["meta"]), atol=0.01).any()
            and all(np.isclose(float(r[c]), v) for c, v in want.items())]
    if not take:
        raise SystemExit("no spectra of EXTRA are cooler than BASE at BASE's [M/H] nodes and shared column values")
    T2 = np.union1d(T, [float(r["teff"]) for r in take])
    G2 = np.union1d(G, [float(r["logg"]) for r in take])
    cube = np.zeros((len(T2), len(G2), len(M), len(W)))
    cube[np.ix_(np.searchsorted(T2, T), np.searchsorted(G2, G), np.arange(len(M)))] = flux
    rows = [(r[base_file], r["teff"], r["logg"], r["meta"], Path(base).name) for r in base_rows]
    for r in take:
        w, f = np.loadtxt(Path(extra) / r[extra_file], comments="#", unpack=True)
        if np.any(np.diff(w) < 0):
            raise SystemExit(f"{r[extra_file]}: wavelengths not in increasing order")
        node = (np.searchsorted(T2, float(r["teff"])), np.searchsorted(G2, float(r["logg"])),
                int(np.argmin(abs(M - float(r["meta"])))))
        cube[node] = bin_mean(w, f, W)
        rows.append((r[extra_file], r["teff"], r["logg"], str(M[node[2]]), Path(extra).name))
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "flux_cube.bin", "wb") as f:
        np.array([len(T2), len(G2), len(M), len(W)], np.int32).tofile(f)
        for a in (T2, G2, M, W):
            a.astype(np.float64).tofile(f)
        cube.ravel(order="F").tofile(f)
    (Path(out) / "lookup_table.csv").write_text("file_name,teff,logg,metallicity,source\n"
                                                + "".join(",".join(r) + "\n" for r in rows))
    sha = hashlib.sha256((Path(base) / "flux_cube.bin").read_bytes()).hexdigest()
    (Path(out) / "extend_atmosphere_grid.json").write_text(json.dumps(dict(
        base=str(base), base_flux_cube_sha256=sha, extra=str(extra), spectra_added=len(take),
        rules=f"EXTRA spectra with Teff < {T.min():g} K, [M/H] at a BASE node, {want or 'no shared columns'}; "
              "bin-averaged onto BASE's wavelengths; not rescaled",
        teff=T2.tolist(), logg=G2.tolist(), meta=M.tolist(), n_wavelength=len(W)), indent=1) + "\n")
    print(f"{out}: {len(take)} spectra added below {T.min():g} K; Teff {T2[0]:g}-{T2[-1]:g}, log g {G2[0]:g}-{G2[-1]:g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("extra")
    p.add_argument("out")
    a = p.parse_args()
    extend(a.base, a.extra, a.out)
