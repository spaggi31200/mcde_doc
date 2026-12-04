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
