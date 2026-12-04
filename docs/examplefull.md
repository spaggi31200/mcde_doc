# Full effective Hamiltonian matrix

Having retrieved the two-electron integrals (ERI), the MO energies, and the number of spatial orbitals from [RHF](./example1.md#rhf), one starts by initializing the MCDE object, and then proceeding as following:

```python
gnew=MCDE31.MCDE(nBas, nO, mo_en, eri_mo, verbose=9)

gnew.spinOptimized=False
gnew.fullCalculation=True
gnew.do_auto_sparse=False

gnew.vout=gnew.vbar() # create vbar coulomb potentials used in self energy
gnew.nspace=gnew.g03spaceSelection() # create G03 space (select elements) (Eq. 4.9)
gnew.sigma3s=gnew.sigma3shoulder() # create coupling self energy (Eq. 4.12)
gnew.HeffSBmat=gnew.createSecondBornEffectiveHam() # create second Born effective Hamiltonian (just quasiparticle energies - selfenergy without body)
gnew.sigma3=gnew.g3sigma() # create the self energy body
gnew.HeffMCDE() # put all together in effective Hamiltonian

eigenenergies,eigenvectors=gnew.exactDiagonalization(gnew.HeffMCDEmat) # get eigensystem of Hamiltonian

```

The `eigenenergies`, and `eigenvectors` can then be used to obtain the [spectral data](./spectraldata.md#fulldiag), or the [peak assignment data](./peakassignpreprocess.md).