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

If the effective Hamiltonian matrix is to big, one can use the Haydock-Lanczos algorithm.

```python
# cb is the effective Hamiltonian and gnew the MCDE object
ac,bc,lv=gnew.LanczosAlgorithmSparse(cb,nBas,returnLanczosVectors=True)
```
`ac` is the diagonal of the tridiagonal Lanczos-matrix, `bc` are the off-diagonal terms, and `lv` are the Lanczos vectors in row format.