"""Peak-assignment labels: row labels match the basis (stored and matrix-free), and assignments do not depend on
the choice of eigenvectors within a degenerate level. No PySCF needed."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from MCDE31 import MCDE  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(5)
n, nO = 9, 3
eps = np.sort(np.concatenate([rng.uniform(-3, -0.5, nO), rng.uniform(0.1, 3, n - nO)]))
Lp = rng.standard_normal((12, n, n)) * 0.15
Lp = Lp + Lp.transpose(0, 2, 1)
eri = np.einsum("Ppq,Prs->pqrs", Lp, Lp)

g = MCDE(n, nO, eps, eri, verbose=0)
g.nspace = g.g03spaceSelection()
seen, trip = set(), []
for e_ in g.nspace:
    t = (e_[0] // 2, e_[1] // 2, e_[2] // 2)
    if t not in seen:
        seen.add(t)
        trip.append(t)

# 1. every row carries the label of its own configuration
for path in ("stored", "operator"):
    for remove in (True, False):
        g.remove_single_values = remove
        H = g.spinAdaptedMCDESparse(False) if path == "stored" else g.spinAdaptedMCDEOperator()
        lab = g.nspace_spatials_MCDE
        N = H.shape[0]
        isolated = int(np.sum(np.diff(H.indptr) <= 1)) if path == "stored" else 0
        wrong = [x for x in range(n, N) if tuple(lab.v(x)) != trip[(x - n) // 2]]
        wrong += [x for x in range(n) if int(lab.v(x)) != x]
        print(f"{path:8s} remove_single_values={remove!s:5s}: {N} rows, {len(wrong)} with a wrong label"
              + (f" ({isolated} isolated rows)" if path == "stored" else ""))
        assert len(wrong) == 0 and len(lab.d1) + len(lab.d3) == N

# 2. degenerate levels: assignment independent of the eigenvectors chosen within a level
g.remove_single_values = True
H = g.spinAdaptedMCDESparse(False).toarray()
N = H.shape[0]
e, v = np.linalg.eigh(H)
e = e.copy()
e[10:13] = e[10]                         # make a threefold and a twofold "degenerate" level
e[20:22] = e[20]
Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
Q2, _ = np.linalg.qr(rng.standard_normal((2, 2)))
v_rot = v.copy()
v_rot[:, 10:13] = v[:, 10:13] @ Q3
v_rot[:, 20:22] = v[:, 20:22] @ Q2
for fn in (g.getTopContributionsInEvec, g.getTopContributionsIn1Evec):
    A, B = fn(e, v, topN=3), fn(e, v_rot, topN=3)
    same = set(A) == set(B) and all(
        list(dict(A[E]).keys()) == list(dict(B[E]).keys())
        and np.allclose(list(dict(A[E]).values()), list(dict(B[E]).values()), atol=1e-10)
        for E in A)
    print(f"{fn.__name__}: unchanged under rotation within degenerate levels: {same}")
    assert same

# 3. ties are ordered by basis index
vt = np.zeros((N, 1))
vt[[n + 7, n + 3, n + 5], 0] = 1 / np.sqrt(3)
r = g.getTopContributionsInEvec(np.array([0.5]), vt, topN=2)[0.5]
assert list(r) == [g.nspace_spatials_MCDE.returnNumLabels(n + 3), g.nspace_spatials_MCDE.returnNumLabels(n + 5)]
print("equal weights are ordered by basis index")
print("ALL TESTS PASSED")
