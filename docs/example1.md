# Setting up an MCDE calculation


To set up an MCDE object one needs the two-electron repulsion integrals (ERI) and molecular orbital energies (MO), and the number of molecular spatial orbitals (nBas) from restricted Hartree-Fock (RHF). One can either get these externally, or simply by using [PySCF](https://pyscf.org/).
Either way, the ERI definition follows the PySCF convention, so the chemist's notation.

## <a id="rhf"></a> MO, ERI, nO, nBas

In this example we will start by getting the ERI, the MO energies, and the `nBas` and number of occupied orbitals `nO` from PySCF. For more info on RHF in PySCF visit [here](https://pyscf.org/user/scf.html).


```python
from pyscf import gto, scf, ao2mo

mol = gto.Mole()
# geometry in Angstrom
mol.unit = "Angstrom"
# geometry of atom/molecule
mol.atom = 'Ne 0 0 0' 

mol.build()

# number of spatial orbitals
nBas=mol.nao
# number of occupied spatial orbitals
nO=sum(mol.nelec)//2
# number of virtual orbitals
nV=nBas-nO


#%% Restricted HF calculation


# do restricted hartree fock calculation
mf = scf.RHF(mol)
mf.kernel()

# write MO energy list and occupation
mf.analyze()


# MO coefficients (column vectors)
mo_coeff=mf.mo_coeff
# MO energies
mo_en=mf.mo_energy
# ERI integrals
eri_mo=ao2mo.full(mol.intor('int2e'),mo_coeff)

```


## Initializing MCDE

To initialize the MCDE object it needs to be loaded from the `MCDE31.py` file. Then some flags can be set for the calculation one wishes to perform.
For more info visit the [Documentation](./api.md).

```python
import MCDE31

# initialize MCDE object
gnew=MCDE31.MCDE(nBas, nO, mo_en, eri_mo, verbose=9)

# some settings
gnew.spinOptimized=True
gnew.do_sparse=True
...

```

From here one can either do a [spin-adapted effective Hamiltonian calculation](./examplesa.md) or a [full effective Hamiltonian calculation](./examplefull.md). Both are mathematically equivalent, with the latter being more memory intensive. After the calculation of the effective Hamiltonian, the spectral data can be retrieved (from [full diagonalization](./spectraldata.md#fulldiag) or [Haydock-Lanczos algorithm](./spectraldata.md#lanczos)), or the [peak assignment data](./peakassignpreprocess.md).

Most of the calculation time goes in the creation of the effective Hamiltonian.