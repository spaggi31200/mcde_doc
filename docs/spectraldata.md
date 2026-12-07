# Retrieving spectral data from MCDE

After having constructed the effective Hamiltonian either [fully](./examplefull.md) or in the [spin-adapted](./examplesa.md) version, one can diagonalize it to retrieve the spectral data.

## Diagonalization

## <a id="fulldiag"></a> direct diagonalization

One can diagonalize the effective Hamiltonian with standard Numpy methods.

```python
import numpy as np
#cb is the effective Hamiltonian
eb,evb=np.linalg.eigh(cb)
```

`eb` and `evb` are the eigenenergies, and eigenvectors.

## <a id="lanczos"></a> Haydock-Lanczos

If the effective Hamiltonian matrix is too big, one can use the Haydock-Lanczos algorithm.
The default way to compute a spectrum, and the eigenvectors for peak assignment, is `spectralFunction`:

```python
gnew = MCDE31.MCDE(nBas, nO, mo_en, eri_mo, verbose=3)
gnew.sparkurs()
gnew.nspace = gnew.g03spaceSelection()

omega = np.linspace(-3.5, 0.0, 4000)
eta = 0.002
spec = gnew.spectralFunction(omega, eta)                                    # MCDE spectrum
spec, eigen, evecs = gnew.spectralFunction(omega, eta, returnEigenvectors=True)
peaks = gnew.getTopContributionsInEvec(eigen, evecs, topN=3)                # peak assignment
spec_sb = gnew.spectralFunction(omega, eta, secondBorn=True)                # second Born
# spec[:,0] = omega, spec[:,1] = A(omega) = sum_i A_ii(omega)
```

By default the Hamiltonian is not built: the [matrix-free operator](./examplesa.md#matrixfree) is split
automatically into its symmetry blocks, and each block is treated by block Lanczos started from all its one-particle
states. The eigenvectors follow from the Lanczos vectors (Eq. (14) of the MCDE paper); since the Krylov space is
exhausted, they are the exact eigenvectors of all states that couple to a one-particle state (the only ones visible in
the spectrum), labelled by `gnew.nspace_spatials_MCDE`. `ritzMinWeight=1e-6` keeps only eigenvectors with at least that
one-particle weight, to save memory. `matrixFree=False` uses the stored matrix (`spinAdaptedMCDESparse`) instead.

`getTopContributionsInEvec` sums the weights $|c_i|^2$ over all eigenvectors of a (degenerate) level before keeping
the `topN` largest, so the assignment does not depend on which eigenvectors an eigensolver returns within a degenerate
level; equal weights are ordered by basis index. The matrix-free route and full diagonalization then give identical
assignments. With the float32 stored matrix (`sparkurs`), rounding errors of about 1e-6 Ha can split degenerate levels
and reorder nearly equal weights.

The rest of this section describes what happens underneath and how to call the routines directly.

A Lanczos recursion started from a vector $\psi_0$ gives one diagonal element of the Green's function,
$-\frac{1}{\pi}\mathrm{Im}\langle\psi_0|G(z)|\psi_0\rangle$, as a continued fraction. The one-particle spectral function
$A(\omega)=\sum_i A_{ii}(\omega)$ therefore needs one recursion per one-particle state $|i\rangle$, or a block recursion
started from all of them. `LanczosSpectrum` does this and sums the results:

```python
# cb is the effective Hamiltonian (sparse, dense, or the matrix-free operator from spinAdaptedMCDEOperator),
# gnew the MCDE object, nBas the number of one-particle states
import numpy as np
omega = np.linspace(-3.5, 0.0, 4000)
eta = 0.002
spec, diag = gnew.LanczosSpectrum(cb, nBas, omega, eta, returnDiagonal=True)
# spec[:,0] = omega, spec[:,1] = A(omega); diag[i] = A_ii(omega)
```

With converged recursions the result agrees with the spectrum from [direct diagonalization](#fulldiag) (`MCDE.AA_vectorized`).
Each $A_{ii}$ is normalized to 1, so $\int A(\omega)\,d\omega = $ `nBas`.

### How it works

1. **Coupled blocks.** The sparsity graph of the matrix is split into connected components. States in different components
   are never coupled (for Ne: gerade and ungerade orbitals), and three-particle states that no orbital can reach are dropped.
   Each component is treated with its own, smaller matrix. A float32 matrix (as produced with `sparkurs`) is converted
   once to float64; otherwise it would be converted again in every product. With the
   [matrix-free operator](./examplesa.md#matrixfree) there is no stored sparsity pattern, and the full space is used.
2. **Block method** (`method="block"`): one block Lanczos recursion per component, started from all its one-particle states
   at once (`LanczosBlock`), until the Krylov space is exhausted. Sparse products and reorthogonalization act on blocks of
   vectors (BLAS-3). The Lanczos vectors are kept: memory about `8*dim**2` bytes for a component of dimension `dim`.
3. **Chain method** (`method="chains"`): one Lanczos chain per one-particle state. Several chains run in lockstep
   (`batchSize`, by default as many as fit in `memoryLimit=4e9` bytes of Lanczos vectors), so that each step needs one
   product of the matrix with a block of vectors, which is much faster per vector. A chain stops when its spectrum on the
   `omega` grid has converged (`convergenceTol`, default `1e-8` relative to the maximum, checked every `checkEvery=100` steps),
   when the residual is below `lanczos_tol`, or after `iterations` steps. With `orthogonalize=False` no
   reorthogonalization is done: memory O(dim) per chain and several times faster per step, but more steps may be needed
   (raise `gnew.iterations` accordingly).
4. `method="auto"` (default) uses the block method for components up to `blockMaxDim=20000` and chains above.
5. **Symmetry blocks of the matrix-free operator** (`detectSymmetry=True`): orbitals are grouped into symmetry classes
   from the integrals ((pq|rr) and (pr|qr) vanish unless p and q transform alike), basis states by the classes of their
   orbitals, and one product of the operator with a random vector per group shows which groups couple
   (`MCDEOperator.couplingBlocks`). For abelian point groups these are the irreducible representations, for atoms the
   parities. Each block gets its own operator (`MCDEOperator.restrict`).

For Ne/aug-cc-pVTZ (dimension 9886) all variants agree with exact diagonalization to about 1e-11 (relative to the
largest peak, $\eta$ = 0.002 Ha).

**Symmetry.** With `method="chains"`, symmetry-equivalent orbitals give identical chains. One can run one representative of
each set and give its multiplicity as a weight (only for orbitals equivalent by symmetry, not accidentally degenerate ones):

```python
spec = gnew.LanczosSpectrum(cb, nBas, omega, eta, method="chains", indices=[0, 1, 2, 5], weights=[1, 1, 3, 3])
```

**Single chains and block recursions.** The coefficients are available directly:

```python
ac, bc, lv = gnew.LanczosAlgorithmSparse(cb, nBas, returnLanczosVectors=True, start=i)   # chain from |i>
A_ii = gnew.AA_Lanczos(omega, eta, ac, bc)

Ab, Bb, lv = gnew.LanczosBlock(cb, starts=range(nBas), returnLanczosVectors=True)
A_diag = gnew.AA_BlockLanczos(omega, eta, Ab, Bb)       # column j: A_jj
T = gnew.blockTridiagonal(Ab, Bb)                        # eigenvectors t of T give lv.T @ t (Eq. 14)
```
`ac` is the diagonal of the tridiagonal Lanczos-matrix, `bc` are the off-diagonal terms, and `lv` are the Lanczos vectors in row format.
Without `start`, a chain starts from the uniform vector $N^{-1/2}\sum_i|i\rangle$ (the behaviour of earlier versions), which gives
$N^{-1}\sum_{ij}G_{ij}$: it contains off-diagonal elements, depends on the arbitrary signs of the orbitals and is not the spectral function. A warning is issued in that case.
