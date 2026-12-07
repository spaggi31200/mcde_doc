"""MCDEOperator (matrix-free) vs the stored spin-adapted matrix and full diagonalization; no PySCF needed."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from MCDE31 import MCDE, MCDEOperator  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(3)
n, nO = 9, 3
eps = np.sort(np.concatenate([rng.uniform(-3, -0.5, nO), rng.uniform(0.1, 3, n - nO)]))
Lp = rng.standard_normal((12, n, n)) * 0.15
Lp = Lp + Lp.transpose(0, 2, 1)
eri = np.einsum("Ppq,Prs->pqrs", Lp, Lp)                  # (pq|rs) with the 8-fold symmetry of real orbitals

g = MCDE(n, nO, eps, eri, verbose=0)
g.data_type_sparse = np.float64
g.sparse_tol = 0.0
g.remove_single_values = False
g.nspace = g.g03spaceSelection()
Hs = g.spinAdaptedMCDESparse(False).toarray()
op = g.spinAdaptedMCDEOperator()
Ho = op.toarray()
print(f"dim {Hs.shape[0]}: max |H_operator - H_stored| = {np.abs(Ho - Hs).max():.1e}")
assert np.abs(Ho - Hs).max() < 1e-12

X = rng.standard_normal((Hs.shape[0], 5))
assert np.abs(op @ X - Hs @ X).max() < 1e-12 and np.abs(op @ X[:, 0] - Hs @ X[:, 0]).max() < 1e-12

# each block separately (the stored matrix restricted to that block)
lab = np.array(["1p"] * n + ["D1", "D2"] * ((Hs.shape[0] - n) // 2))
for blk, (ra, cb) in {"wing": ("1p", "D1"), "D1D1": ("D1", "D1"), "D2D2": ("D2", "D2"), "D1D2": ("D1", "D2")}.items():
    Hb = MCDEOperator(eps, eri, nO, op.triples, zero_isolated=False, blocks=[blk]).toarray()
    m = np.ix_(lab == ra, lab == cb)
    ref = Hs[m] - (np.diag(np.diag(Hs))[m] if ra == cb else 0)
    got = Hb[m] - (np.diag(np.diag(Hb))[m] if ra == cb else 0)
    print(f"block {blk:5s}: max diff {np.abs(got - ref).max():.1e}")
    assert np.abs(got - ref).max() < 1e-12

omega = np.linspace(-9, 9, 6001)
eta = 0.02
e, v = np.linalg.eigh(Hs)
A_exact = MCDE.AA_vectorized(omega, eta, e, v, n)[:, 1]
g.iterations = 4 * Hs.shape[0]
for method in ("block", "chains"):
    A = g.LanczosSpectrum(op, n, omega, eta, method=method)[:, 1]
    err = np.abs(A - A_exact).max() / A_exact.max()
    print(f"LanczosSpectrum({method}) with the operator vs full diagonalization: {err:.1e}")
    assert err < 1e-8
# second Born (with a virtual-energy shift) against the stored second-Born matrix
g.shift_virtual_energy = 0.3
g.mcde = False
Hsb = g.spinAdaptedMCDESparseOrig(True).toarray()
g.mcde = True
opsb = g.spinAdaptedMCDEOperator(secondBorn=True)
print(f"second Born: max |H_operator - H_stored| = {np.abs(opsb.toarray() - Hsb).max():.1e}")
assert np.abs(opsb.toarray() - Hsb).max() < 1e-12
e2, v2 = np.linalg.eigh(Hsb)
A_sb_exact = MCDE.AA_vectorized(omega, eta, e2, v2, n)[:, 1]
g.shift_virtual_energy = 0.0

# the default entry point: stored (default) and matrix-free, MCDE and second Born
g.iterations = 4 * Hs.shape[0]
A_def, H_def = g.spectralFunction(omega, eta, returnHamiltonian=True)
assert not isinstance(H_def, MCDEOperator) and np.abs(H_def.toarray() - Hs).max() < 1e-12
print("spectralFunction default uses the stored matrix of spinAdaptedMCDESparse")
for mf in (True, False):
    A = g.spectralFunction(omega, eta, matrixFree=mf)[:, 1]
    err = np.abs(A - A_exact).max() / A_exact.max()
    print(f"spectralFunction(matrixFree={mf}) vs full diagonalization: {err:.1e}")
    assert err < 1e-8
g.shift_virtual_energy = 0.3
for mf in (True, False):
    A = g.spectralFunction(omega, eta, secondBorn=True, matrixFree=mf)[:, 1]
    err = np.abs(A - A_sb_exact).max() / A_sb_exact.max()
    print(f"spectralFunction(secondBorn=True, matrixFree={mf}) vs full diagonalization: {err:.1e}")
    assert err < 1e-8
g.shift_virtual_energy = 0.0

# a chain stopped by the iteration limit before convergence must warn
g.iterations = 20
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    g.spectralFunction(omega, eta, matrixFree=True, orthogonalize=False, checkEvery=5)
    assert any("before its spectrum converged" in str(x.message) for x in w)
print("unconverged chains are reported")
print("ALL TESTS PASSED")
