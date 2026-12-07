"""
MCDE one-particle spectral function and peak assignment for Ne (aug-cc-pVTZ and aug-cc-pVQZ by default).

For every basis set:
  1. RHF with PySCF (MO energies, MO integrals in chemist's notation)
  2. MCDE object with the usual settings (sparkurs, g03 three-particle space)
  3. spectral function A(w) = sum_i A_ii(w) with the default route of spectralFunction: matrix-free operator,
     split into symmetry blocks, block Lanczos per block; with returnEigenvectors=True the eigenvectors follow from
     the Lanczos vectors (Eq. (14)) and are exact, since the Krylov space is exhausted
  4. peak assignment with getTopContributionsInEvec (weights summed over degenerate levels, top N kept)

Output in --outdir, per basis set:
  Ne_<basis>_spectrum.dat   columns: omega (Ha), omega (eV), A(omega) (1/Ha)
  Ne_<basis>_peaks.txt      levels with pole strength >= --minweight: energy, binding energy, pole strength,
                            degeneracy and the topN configurations with their relative weights
  Ne_<basis>_peaks.json     the same, machine-readable

Configurations are written as {i, j, l} with MO labels: occupied MOs by shell (1s, 2s, 2p), virtual MOs by angular
momentum (s, p, d, f, ...), with the MO index in brackets, e.g. {2p[4], 2s[1], s[8]}. For a one-particle state the
label is the MO itself. In {i, j, l}, i and j are the two holes and l the particle (2h1p, i.e. ionization with
excitation: 2p^-1 2s^-1 s*), or i and j two particles and l the hole (2p1h).

Usage:
  python ne_mcde_spectra.py                                 # aug-cc-pVTZ and aug-cc-pVQZ
  python ne_mcde_spectra.py --basis aug-cc-pvtz --eta 0.002 --emin -35 --emax 0 --topN 3

MCDE31.py must be importable (default: ../src relative to this script, or --src /path/to/mcde_doc/src).
Memory and time (block Lanczos keeps its Lanczos vectors, on disk-backed memory when large; the Lanczos matrix of each
symmetry block is diagonalized in memory): aug-cc-pVTZ about 1 GB and 2 minutes on 2 cores; aug-cc-pVQZ about
8-10 GB (two dense 15000 x 15000 arrays per symmetry block plus the integrals) and about one hour on 2 cores.
On a machine with 8 GB in total the aug-cc-pVQZ run is stopped by the system for lack of memory.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from pyscf import gto, scf, ao2mo

HARTREE_TO_EV = 27.211386245988

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--basis", nargs="+", default=["aug-cc-pvtz", "aug-cc-pvqz"])
parser.add_argument("--eta", type=float, default=0.002, help="Lorentzian broadening in Ha (default 0.002)")
parser.add_argument("--emin", type=float, default=-35.0, help="lowest energy of the spectrum in Ha")
parser.add_argument("--emax", type=float, default=0.0, help="highest energy of the spectrum in Ha")
parser.add_argument("--npts", type=int, default=35001, help="number of energy points")
parser.add_argument("--topN", type=int, default=3, help="configurations listed per peak")
parser.add_argument("--minweight", type=float, default=1e-3,
                    help="keep levels with pole strength (one-particle weight) >= minweight")
parser.add_argument("--outdir", default=".")
parser.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"),
                    help="folder containing MCDE31.py")
args = parser.parse_args()

sys.path.insert(0, args.src)
import MCDE31  # noqa: E402

os.makedirs(args.outdir, exist_ok=True)
omega = np.linspace(args.emin, args.emax, args.npts)

for basis in args.basis:
    t0 = time.perf_counter()
    print(f"\n=== Ne {basis} ===", flush=True)

    # 1. RHF
    mol = gto.Mole()
    mol.unit = "Angstrom"
    mol.atom = "Ne 0 0 0"
    mol.basis = basis
    mol.verbose = 0
    mol.build()
    nBas = mol.nao
    nO = sum(mol.nelec) // 2
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    mo_en = mf.mo_energy
    eri_mo = ao2mo.restore(1, ao2mo.full(mol, mf.mo_coeff), nBas)       # full (pq|rs) array
    print(f"RHF energy {mf.e_tot:.8f} Ha, nBas {nBas}, nO {nO}", flush=True)

    # MO labels from the angular momentum of each MO (pure for an atom): occupied MOs by shell (1s, 2s, 2p),
    # virtual MOs by angular momentum only (s, p, d, ...); the MO index is added in brackets.
    lchar = "spdfghik"
    ao_l = np.array([lchar.index(t[2].lstrip("0123456789")[0]) for t in mol.ao_labels(fmt=False)])
    S = mol.intor("int1e_ovlp")
    mo_labels, nshell, shell_of = [], defaultdict(int), {}
    for p in range(nBas):
        c = mf.mo_coeff[:, p]
        pop = c * (S @ c)                                    # Mulliken population of MO p per AO
        l = int(np.argmax([pop[ao_l == L].sum() for L in range(ao_l.max() + 1)]))
        if p >= nO:
            mo_labels.append(f"{lchar[l]}[{p}]")
            continue
        key = (l, round(float(mo_en[p]), 6))                 # degenerate partners belong to the same shell
        if key not in shell_of:
            nshell[l] += 1
            shell_of[key] = f"{l + nshell[l]}{lchar[l]}"
        mo_labels.append(f"{shell_of[key]}[{p}]")

    # 2. MCDE object
    gnew = MCDE31.MCDE(nBas, nO, mo_en, eri_mo, verbose=1)
    gnew.sparkurs()
    gnew.nspace = gnew.g03spaceSelection()

    # 3. spectrum and eigenvectors (default: matrix-free operator, symmetry blocks, block Lanczos)
    t = time.perf_counter()
    spec, eigen, evecs = gnew.spectralFunction(omega, args.eta, returnEigenvectors=True,
                                               ritzMinWeight=args.minweight / 10)
    # (per eigenvector; a level's pole strength is summed over its degenerate eigenvectors, so the per-vector
    #  threshold is lower than --minweight; safe for degeneracies up to 10)
    print(f"spectrum and {len(eigen)} eigenvectors in {time.perf_counter() - t:.0f} s "
          f"(dimension {nBas + len(gnew.nspace_spatials_MCDE.d3)})", flush=True)

    # 4. peak assignment, levels grouped as in getTopContributionsInEvec
    peaks = gnew.getTopContributionsInEvec(eigen, evecs, ao_labels=mo_labels, topN=args.topN)
    levels = defaultdict(list)
    for k, E in enumerate(eigen):
        levels[round(float(E), 5)].append(k)
    strength = {E: float((evecs[:nBas, ks] ** 2).sum()) for E, ks in levels.items()}

    # shell summary: total weight of each level summed over equivalent configurations, e.g. all {2p, 2p, p}
    # configurations -> "2p^-2 p". Independent of the (arbitrary) orientation of degenerate orbitals.
    shell = [m.split("[")[0] for m in mo_labels]
    lab = gnew.nspace_spatials_MCDE
    row_key = []
    for x in range(evecs.shape[0]):
        if x < nBas:
            row_key.append(shell[x])
            continue
        i, j, l = (int(q) for q in lab.v(x))
        if i < nO:                                        # 2h1p: holes i, j; particle l
            holes = sorted([shell[i], shell[j]])
            hs = f"{holes[0]}^-2" if holes[0] == holes[1] else f"{holes[0]}^-1 {holes[1]}^-1"
            row_key.append(f"{hs} {shell[l]}")
        else:                                             # 2p1h: particles i, j; hole l
            parts = sorted([shell[i], shell[j]])
            ps = f"{parts[0]}^2" if parts[0] == parts[1] else f"{parts[0]} {parts[1]}"
            row_key.append(f"{shell[l]}^-1 {ps} (2p1h)")
    row_key = np.array(row_key)
    keys_u, key_idx = np.unique(row_key, return_inverse=True)

    def shell_summary(E, ntop=3):
        w = (evecs[:, levels[E]] ** 2).sum(axis=1)
        tot = np.bincount(key_idx, weights=w, minlength=len(keys_u))
        top = np.argsort(tot)[::-1][:ntop]
        return {str(keys_u[t]): float(tot[t] / w.sum()) for t in top}

    rows = []
    for E in sorted(peaks, reverse=True):                 # lowest binding energy first
        if E > args.emax or E < args.emin or strength[E] < args.minweight:
            continue
        rows.append(dict(energy_Ha=E, energy_eV=E * HARTREE_TO_EV, binding_eV=-E * HARTREE_TO_EV,
                         pole_strength=strength[E], degeneracy=len(levels[E]),
                         shell_configurations=shell_summary(E),
                         configurations={str(c): float(w) for c, w in
                                         sorted(peaks[E].items(), key=lambda x: -x[1])}))

    stem = os.path.join(args.outdir, f"Ne_{basis}")
    np.savetxt(f"{stem}_spectrum.dat", np.column_stack((omega, omega * HARTREE_TO_EV, spec[:, 1])),
               header=f"Ne {basis}, MCDE, eta = {args.eta} Ha\nomega (Ha)  omega (eV)  A(omega) (1/Ha)")
    with open(f"{stem}_peaks.json", "w") as fh:
        json.dump(dict(basis=basis, eta_Ha=args.eta, rhf_energy=mf.e_tot, mo_labels=mo_labels, peaks=rows),
                  fh, indent=1)
    with open(f"{stem}_peaks.txt", "w") as fh:
        fh.write(f"# Ne {basis}: MCDE levels with pole strength >= {args.minweight}, energies from Lanczos "
                 f"eigenvalues\n# shells: fraction of the level's weight per shell configuration (all equivalent "
                 f"configurations summed)\n# configurations: getTopContributionsInEvec, top {args.topN} "
                 f"(relative weights)\n# {'E (Ha)':>12} {'BE (eV)':>10} {'strength':>9} {'deg':>4}  shells | "
                 f"configurations\n")
        for r in rows:
            sh = ", ".join(f"{c} {w:.3f}" for c, w in r["shell_configurations"].items())
            conf = ", ".join(f"{c} {w:.3f}" for c, w in r["configurations"].items())
            fh.write(f"  {r['energy_Ha']:12.5f} {r['binding_eV']:10.4f} {r['pole_strength']:9.5f} "
                     f"{r['degeneracy']:4d}  {sh} | {conf}\n")

    print(f"{len(rows)} levels with pole strength >= {args.minweight}; strongest:")
    for r in sorted(rows, key=lambda r: -r["pole_strength"])[:8]:
        top, wt = next(iter(r["shell_configurations"].items()))
        print(f"   BE {r['binding_eV']:9.3f} eV  strength {r['pole_strength']:.4f}  deg {r['degeneracy']}  "
              f"{top} ({wt:.2f})")
    print(f"files: {stem}_spectrum.dat, {stem}_peaks.txt, {stem}_peaks.json  "
          f"(total {time.perf_counter() - t0:.0f} s)", flush=True)
