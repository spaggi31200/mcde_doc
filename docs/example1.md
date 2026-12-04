# Setting up an MCDE calculation


To set up an MCDE object one needs the two-electron repulsion integrals (ERI) and molecular orbital energies (MO), and the number of molecular spatial orbitals (nBas) from restricted Hartree-Fock (RHF). One can either get these externally, or simply by using [PySCF](https://pyscf.org/).
Either way, the ERI definition follows the PySCF convention, so the chemist's notation. And no symmetry is applied (so 8-fold symmetry).

In this example we will start by getting the ERI, the MO energies, and the nBas from PySCF.


```python
import pyscf


```