"""Check LanczosSpectrum (one chain per A_ii) against exact diagonalization (AA_vectorized)."""
import os
import sys
import warnings

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from MCDE31 import MCDE  # noqa: E402

rng = np.random.default_rng(0)
nbas, n3 = 8, 120
M = nbas + n3


def model_hamiltonian(seed):
    r = np.random.default_rng(seed)
    H = np.zeros((M, M))
    H[:nbas, :nbas] = np.diag(np.sort(r.uniform(-2, 1, nbas)))      # one-particle block: MO energies
    H[nbas:, nbas:] = np.diag(r.uniform(-4, 2, n3))                   # three-particle block (diagonal part)
    C = 0.15 * r.standard_normal((nbas, n3))                          # 1p-3p coupling ("shoulder")
    H[:nbas, nbas:] = C
    H[nbas:, :nbas] = C.T
    off = 0.02 * r.standard_normal((n3, n3))
    H[nbas:, nbas:] += off + off.T
    return H


H = model_hamiltonian(1)
# one uncoupled orbital, to exercise the breakdown-at-step-0 path
H[3, nbas:] = 0
H[nbas:, 3] = 0
Hs = sp.csr_matrix(H)

g = MCDE(4, 2, np.zeros(4), np.zeros((4, 4, 4, 4)), verbose=0)
g.iterations = M + 5                       # long enough for exact Krylov spaces

omega = np.linspace(-5, 3, 3000)
eta = 0.02

e, v = np.linalg.eigh(H)
A_exact = MCDE.AA_vectorized(omega, eta, e, v, nbas)[:, 1]

A_trace = g.LanczosSpectrum(Hs, nbas, omega, eta, method="block")[:, 1]
err = np.abs(A_trace - A_exact).max() / A_exact.max()
print(f"block Lanczos vs exact diagonalization:      rel. max diff = {err:.2e}")
assert err < 1e-8
A_chain = g.LanczosSpectrum(Hs, nbas, omega, eta, method="chains")[:, 1]
g.iterations = 3000
A_noorth = g.LanczosSpectrum(Hs, nbas, omega, eta, orthogonalize=False, convergenceTol=1e-12, checkEvery=50)[:, 1]
g.iterations = M + 5
print(f"chains without reorthogonalization vs exact: rel. max diff = {np.abs(A_noorth - A_exact).max() / A_exact.max():.2e}")
assert np.abs(A_noorth - A_exact).max() / A_exact.max() < 1e-6
err = np.abs(A_chain - A_exact).max() / A_exact.max()
print(f"per-orbital chains vs exact diagonalization: rel. max diff = {err:.2e}")
assert err < 1e-8
# single chains through the public routine give the same A_ii as the block method
_, diag = g.LanczosSpectrum(Hs, nbas, omega, eta, method="block", returnDiagonal=True)
for i in range(nbas):
    a, b = g.LanczosAlgorithmSparse(Hs, nbas, start=i)
    assert np.abs(MCDE.AA_Lanczos(omega, eta, a, b)[:, 1] - diag[i]).max() < 1e-8 * A_exact.max()
print("LanczosAlgorithmSparse(start=i) reproduces each A_ii of the block method")

# dense matrix input gives the same
A_dense = g.LanczosSpectrum(H, nbas, omega, eta)[:, 1]
assert np.abs(A_dense - A_trace).max() / A_exact.max() < 1e-10

# invariance under the arbitrary sign of an orbital
D = sp.diags(np.where(np.arange(M) == 1, -1.0, 1.0))
A_flip = g.LanczosSpectrum(D @ Hs @ D, nbas, omega, eta)[:, 1]
print(f"after flipping the sign of orbital 1:        rel. max diff = {np.abs(A_flip - A_trace).max() / A_exact.max():.2e}")
assert np.abs(A_flip - A_trace).max() / A_exact.max() < 1e-8

# legacy single uniform vector: differs from the trace and is sign dependent
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    a, b = g.LanczosAlgorithmSparse(Hs, nbas)
    a2, b2 = g.LanczosAlgorithmSparse(D @ Hs @ D, nbas)
    assert any("uniform" in str(x.message) for x in w)
A_old = nbas * MCDE.AA_Lanczos(omega, eta, a, b)[:, 1]
A_old_flip = nbas * MCDE.AA_Lanczos(omega, eta, a2, b2)[:, 1]
print(f"legacy uniform vector vs exact (x N):        rel. max diff = {np.abs(A_old - A_exact).max() / A_exact.max():.2e}")
print(f"legacy uniform vector, after sign flip:      rel. max diff = {np.abs(A_old_flip - A_old).max() / A_exact.max():.2e}")

# AA_Lanczos is normalized: integral of A_ii = 1, so integral of the trace = nbas
wide = np.linspace(-60, 60, 400001)
A_wide = g.LanczosSpectrum(Hs, nbas, wide, eta)[:, 1]
integral = np.trapezoid(A_wide, wide)
print(f"integral of A(omega) = {integral:.3f} (expected about {nbas}, minus Lorentzian tails)")
assert abs(integral - nbas) < 0.01

# symmetry reduction via indices/weights reproduces the full sum when orbitals are equivalent
Hsym = np.zeros((2 * M, 2 * M))
Hsym[:M, :M] = H
Hsym[M:, M:] = H                     # two identical copies; one-particle states 0..nbas-1 and M..M+nbas-1
perm = list(range(nbas)) + list(range(M, M + nbas)) + list(range(nbas, M)) + list(range(M + nbas, 2 * M))
Hsym = Hsym[np.ix_(perm, perm)]
g.iterations = 2 * M + 5
A_full = g.LanczosSpectrum(sp.csr_matrix(Hsym), 2 * nbas, omega, eta)[:, 1]
A_red = g.LanczosSpectrum(sp.csr_matrix(Hsym), 2 * nbas, omega, eta, indices=range(nbas), weights=[2] * nbas, method="chains")[:, 1]
assert np.abs(A_full - A_red).max() / A_full.max() < 1e-8
print("symmetry-reduced chains (indices/weights) reproduce the full sum")
print("ALL TESTS PASSED")
