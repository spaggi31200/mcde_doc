# spin-adapted effective Hamiltonian

Having retrieved the two-electron integrals (ERI), the MO energies, and the number of spatial orbitals from [RHF](./example1.md#rhf), one starts by initializing the MCDE object, and then calling the method [`sparkurs`](./api.md) which selects some flags to optimize performance of the calculation (such as going from `np.float64` to `np.float32`), and sets up a spin-adapted effective Hamiltonian calculation.

```python
gnewb = MCDE2409_parallel.MCDE(nBas, nO, mo_en, eri_mo,verbose=3)
gnewb.sparkurs()

# sets the three-particle space
gnewb.nspace = gnewb.g03spaceSelection()

# the actual construction of the MCDE effective Hamiltonian, returns a sparse matrix
cb=gnewb.spinAdaptedMCDESparse(False).toarray()  
```

`cb` is the effective Hamiltonian matrix which can be either [directly diagonalized](./spectraldata.md#fulldiag), or iteratively solved by [Haydock-Lanczos](./spectraldata.md#lanczos).

### Chunked calculation

If the number of spatial orbitals is quite large, one can use a slower, albeit much more memory efficient spin-adapted Hamiltonian, which basically calculates the effective Hamiltonian space "in chunks".

```python
...
cc=gnewc.spinAdaptedMCDESparseChunks(False).toarray()
```

`cc` is like `cb`, also a matrix.

### <a id="matrixfree"></a> Matrix-free effective Hamiltonian

For large basis sets the stored matrix becomes the bottleneck: `spinAdaptedMCDESparse` builds the three-particle
block as a dense array before converting it, so memory grows as the square of the dimension. Since the Lanczos
algorithm only needs products $H x$, one can use the matrix-free operator instead:

```python
gnewb = MCDE31.MCDE(nBas, nO, mo_en, eri_mo, verbose=3)
gnewb.sparkurs()
gnewb.nspace = gnewb.g03spaceSelection()

spec = gnewb.spectralFunction(omega, eta)    # default: matrix-free

# equivalently, step by step
op = gnewb.spinAdaptedMCDEOperator()       # nothing is built; seconds, little memory
spec = gnewb.LanczosSpectrum(op, nBas, omega, eta)
```

`spinAdaptedMCDEOperator(secondBorn=True)` gives the second-Born effective Hamiltonian
(as `spinAdaptedMCDESparseOrig(True)`). Eigenvectors for peak assignment come from block Lanczos
(`spectralFunction(..., returnEigenvectors=True)`); for a full diagonalization of a small system, `op.toarray()` gives
the dense matrix.

`op` is a `scipy.sparse.linalg.LinearOperator` with the same basis and ordering as `spinAdaptedMCDESparse`
(one-particle states, then D1 and D2 for every spatial configuration). It evaluates $H x$ directly from the
two-electron integrals, with the Kronecker deltas of the self-energy (Eq. (6), Appendix A) worked out analytically:
every three-particle block reduces to three contractions,
$\sum_{mo}(im|jo)X_{mol}$, $\sum_{ok}(io|kl)X_{jok}$ and $\sum_{ok}(il|ko)X_{jok}$, evaluated as dense matrix
products in each channel (2h1p and 2p1h). The cost of a product is of the order of the number of nonzero matrix
elements; the memory is that of a few integral blocks, the largest with $n_V^4$ elements. Products are in float64
and no elements are dropped (no `sparse_tol`). For small systems, `op.toarray()` gives the dense matrix.

`gnewb.nspace_spatials_MCDE` then labels every basis state in basis order.

Measured for Ne (2-core machine, 8 GB; `sparkurs` settings for the stored matrix):

| | aug-cc-pVTZ (dim 9886) | aug-cc-pVQZ (dim 30830) |
|---|---|---|
| stored matrix: build / peak memory | 6 s / 3.2 GB | out of memory |
| operator: build / memory | < 1 s / 50 MB | 1 s / 0.4 GB |
| one product $Hx$ (stored / operator) | 10 ms / 9 ms | – / – |
| spectrum, 46 resp. 80 chains without reorthogonalization | 270 s | 54 min |
| spectrum + eigenvectors, block Lanczos with symmetry blocks (stored / operator) | 123 s / 137 s | – / – |

With the operator, all Lanczos variants agree with full diagonalization (aug-cc-pVTZ) to about 1e-11 of the
largest peak. The stored float32 matrix itself gives deviations of about 1e-4 in the aug-cc-pVTZ spectrum.

