#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 14:48:19 2025

@author: Stefano Paggi (stefanopaggi@ymail.com)
"""

from pyscf import gto
from pyscf import scf
import numpy as np
import os, sys


filename=""

if len(sys.argv) > 4:                                                                                 $
    NAME = sys.argv[1]                                                                                $
    ATOM = sys.argv[2]
    MOL1 = sys.argv[3]
    MOL2 = sys.argv[4]
else:                                                                                                 $
    print("ERROR!")                                                                                    
    sys.exit() 



def chop(expr, delta=10**-10):
    if isinstance(expr, (int, float, complex)):
        return 0 if -delta <= expr <= delta else expr
    else:
        return [chop(x) for x in expr]

mol_name=NAME
mol = gto.Mole()
mol2 = gto.Mole()
mol.unit = "Angstrom"

mol.atom = ATOM
mol2.atom = mol.atom

mol.basis=MOL1 #lower basis
mol2.basis=MOL2 #bigger basis
    
mol.build()
mol2.build()

nBas=mol.nao
nO=sum(mol.nelec)//2
nV=nBas-nO

nBas2=mol2.nao
nO2=sum(mol2.nelec)//2
nV2=nBas2-nO2

print(mol_name+" augccpcvtz orbitals: ",nBas)
print(mol_name+" augccpcvqz orbitals: ",nBas2)



mf = scf.RHF(mol).density_fit().run()
mf2 = scf.RHF(mol2).density_fit().run()
mf.analyze()
S12 = gto.intor_cross('int1e_ovlp', mol, mol2)

C1 = mf.mo_coeff
C2 = mf2.mo_coeff

S_mo = np.array(chop(C1.T @ S12 @ C2))

ao1=mol.ao_labels()
ao2=mol2.ao_labels()

e = mf.mo_energy
e2 = mf2.mo_energy

def getLargestContr(numb):
    a=S_mo[numb,:]
    anorm=np.sum(S_mo[numb,:]**2)
    idx = np.argsort(a**2)[-1:][::-1]
    
    tol = 1e-6  # Hartree

    for i in idx:


        
        degenerate = np.where(np.abs(e - e[numb]) < tol)[0]
        degenerate2 = np.where(np.abs(e2 - e2[i]) < tol)[0]
        
        stringlabel1='[\n'        
        for degs in degenerate:
            a1=C1[:,degs]
            idxx = np.argsort(a1**2)[-3:][::-1]
            norm=np.sum(a1**2)
            stringlabel1+='  '+str(degs)+': '
            for index in idxx:
                stringlabel1+='   '+ao1[index]+'('+str(np.round(100*a1[index]**2/norm,decimals=2))+'%)+'
            stringlabel1=stringlabel1[:-1]
            stringlabel1+=',\n'
        stringlabel1=stringlabel1[:-2]
        stringlabel1+='\n]'
        
        
        stringlabel2='[\n' 
        for degs in degenerate2:
            a1=C2[:,degs]
            idxx = np.argsort(a1**2)[-3:][::-1]
            norm=np.sum(a1**2)
            stringlabel2+='  '+str(degs)+': '
            for index in idxx:
                stringlabel2+='   '+ao2[index]+'('+str(np.round(100*a1[index]**2/norm,decimals=2))+'%)+'
            stringlabel2=stringlabel2[:-1]
            stringlabel2+=',\n'
        stringlabel2=stringlabel2[:-2]
        stringlabel2+='\n]'
        
        return [f"TZ {numb} with deg{stringlabel1} has biggest MO overlap with QZ {i} with deg{stringlabel2} with {np.round(100*a[i]**2/anorm,decimals=2)}% weight",i]

TZ2QZList=np.zeros(len(ao1))
with open(filename+mol_name+"AOMOassign_cross.txt", "w") as f:                                           
                                                                                                
                                                                  
    for numb in range(len(ao1)):
        a,b=getLargestContr(numb)
        TZ2QZList[numb]=b                                                                                                                      
        f.write(a)
        f.write('\n #######################\n')

                                                                                                                                                                     
np.savetxt(filename+mol_name+"AOMOassign_cross_quickassign.csv", TZ2QZList, delimiter=",", fmt='%.10f')     
