#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
(3,1)-MCDE code.

The following class contains functionalities
to calculate the (3,1)-MCDE effective Hamiltonian,
both as a full Hamiltonian, as well as an effective Hamiltonian. The possibility to save and load instances of the class are included too, as well as creation of spectral data, and the creation of peak assignment data.


@author: Stefano Paggi (stefanopaggi@ymail.com)

For full documentation visit: https://spaggi31200.github.io/mcde_doc/

MIT License

Copyright (c) 2026 spaggi31200

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import numpy as np
import scipy.linalg
import time
import warnings
from scipy.sparse import lil_matrix, csr_matrix
import scipy.sparse as sp_sparse
import scipy.sparse.csgraph as sp_csgraph
import scipy.sparse.linalg as sp_linalg
from collections import defaultdict
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import os


class MCDEOperator(sp_linalg.LinearOperator):
    """
    Matrix-free spin-adapted (3,1)-MCDE effective Hamiltonian (Appendix A of the MCDE paper, doublet channel).

    The basis and its ordering are those of `MCDE.spinAdaptedMCDESparse`: the nBas one-particle states first, then for
    every spatial three-particle configuration (i>=j, l) of `triples` the D1 state followed by the D2 state.
    Instead of storing the matrix, a product H @ x is evaluated with the Kronecker deltas of Eq. (6) worked out
    analytically: with the D1 (D2) amplitudes written as a tensor X1 (X2) symmetric (antisymmetric) in its first two
    indices, every three-particle block reduces to three contractions with the two-electron integrals,

        T[i,j,l] = sum_mo (im|jo) X[m,o,l]          (delta_lk terms)
        J[i,j,l] = sum_ok (io|kl) X[j,o,k]          (delta_mj, delta_io, delta_oj, delta_im terms)
        K[i,j,l] = sum_ok (il|ko) X[j,o,k]

    done separately for the 2h1p (i,j occupied, l virtual) and 2p1h (i,j virtual, l occupied) channels, which do not
    couple. With x1 = D1 and x2 = D2 amplitudes, P = +1 (2p1h) or -1 (2h1p), s_ij = 1/sqrt(2)**delta_ij:

        (H x)_D1 = e3p x1 + s_ij P [2 T1 - (2J1 - K1)_ij - (2J1 - K1)_ji + sqrt(3) (K2_ij + K2_ji)] + coupling to 1p
        (H x)_D2 = e3p x2 +      P [2 T2 + (2J2 - 3K2)_ij - (2J2 - 3K2)_ji + sqrt(3) (K1_ji - K1_ij)] + coupling to 1p

    The cost of a product is of the order of the number of nonzero matrix elements, but no matrix is built or stored,
    and the contractions run as dense matrix-matrix products (BLAS-3). `matmat` treats blocks of vectors at once.

    Parameters:
        mo_en   : orbital energies (nBas,)
        eri     : two-electron integrals in chemist's notation (pq|rs), shape (nBas,)*4
        nO      : number of occupied spatial orbitals
        triples : spatial three-particle configurations (i, j, l), i >= j, in basis order (sequence of 3-tuples)
        zero_isolated : if True, the decoupled D2 states with i = j get a zero diagonal (as
                  `remove_single_values=True` does for the stored matrix), otherwise e_i + e_j - e_l
        blocks  : subset of {"e1p", "e3p", "wing", "D1D1", "D2D2", "D1D2"}; default all (the MCDE Hamiltonian).
                  {"e1p", "e3p", "wing"} gives the second-Born effective Hamiltonian.
        virtual_shift : added to the energies of virtual orbitals in the three-particle diagonal only (as
                  `shift_virtual_energy` in the second-Born part of `spinAdaptedMCDESparse`)
        one_particle : orbitals in the one-particle block (default all, in order); used by `restrict`
    """

    def __init__(self, mo_en, eri, nO, triples, zero_isolated=True, blocks=None, virtual_shift=0.0,
                 one_particle=None):
        n = len(mo_en)
        self.nBas = n
        self.orbs = np.arange(n) if one_particle is None else np.asarray(one_particle, dtype=np.int64)
        self.n = n1 = len(self.orbs)                    # size of the one-particle block
        self.eri, self.mo_en, self.virtual_shift = eri, mo_en, virtual_shift
        self.init_blocks = blocks
        self.nO = nO
        self.eps = np.asarray(mo_en, dtype=np.float64)
        self.blocks = set(blocks) if blocks is not None else {"e1p", "e3p", "wing", "D1D1", "D2D2", "D1D2"}
        trip = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
        self.triples = trip
        dim = n1 + 2 * len(trip)
        super().__init__(dtype=np.float64, shape=(dim, dim))
        eri = np.asarray(eri)
        occ, vir = np.arange(nO), np.arange(nO, n)
        self.channels = []
        for P_sign, Pr, Sr in ((-1.0, occ, vir), (1.0, vir, occ)):          # 2h1p, 2p1h
            i, j, l = trip[:, 0], trip[:, 1], trip[:, 2]
            sel = np.isin(i, Pr) & np.isin(j, Pr) & np.isin(l, Sr)
            t = np.flatnonzero(sel)
            if t.size == 0:
                continue
            nP, nS, p0, s0 = len(Pr), len(Sr), Pr[0], Sr[0]
            ii, jj, ll = i[t] - p0, j[t] - p0, l[t] - s0
            if np.any(ii < jj):
                raise ValueError("three-particle configurations must have i >= j")
            e_sh = self.eps + np.where(np.arange(n) >= nO, virtual_shift, 0.0)
            ch = dict(P=P_sign, nP=nP, nS=nS, t=t, ii=ii, jj=jj, ll=ll, diag=(ii == jj),
                      e3=e_sh[i[t]] + e_sh[j[t]] - e_sh[l[t]])
            # ladder in packed pair form (X1 symmetric, X2 antisymmetric in (m,o); only i >= j is needed):
            #   T1[i>=j] = sum_{m>=o} Lp[(ij),(mo)] X1[m,o],  Lp = (im|jo) + (io|jm) for m>o, (im|jm) for m=o
            #   T2[i>j]  = sum_{m>o}  Lm[(ij),(mo)] X2[m,o],  Lm = (im|jo) - (io|jm)
            G = eri[np.ix_(Pr, Pr, Pr, Pr)].astype(np.float64).transpose(0, 2, 1, 3)      # G[i,j,m,o] = (im|jo)
            pi, pj = np.tril_indices(nP)                                                  # pairs i >= j
            qi, qj = np.tril_indices(nP, -1)                                              # pairs i > j
            ch["Lp"] = (G[pi[:, None], pj[:, None], pi[None, :], pj[None, :]]
                        + np.where(pi != pj, 1.0, 0.0)[None, :] * G[pi[:, None], pj[:, None], pj[None, :], pi[None, :]])
            ch["Lm"] = (G[qi[:, None], qj[:, None], qi[None, :], qj[None, :]]
                        - G[qi[:, None], qj[:, None], qj[None, :], qi[None, :]])
            del G
            ch["pid"] = ii * (ii + 1) // 2 + jj                                           # index of (i>=j) in pi,pj
            ch["qid"] = np.where(ii > jj, ii * (ii - 1) // 2 + jj, 0)                     # index of (i>j) in qi,qj
            # Coulomb-like: (io|kl) as matrix [(i,l),(o,k)]
            ch["J"] = np.ascontiguousarray(eri[np.ix_(Pr, Pr, Sr, Sr)].astype(np.float64)
                                           .transpose(0, 3, 1, 2).reshape(nP * nS, nP * nS))
            # exchange-like: (il|ko) as matrix [(i,l),(o,k)]
            ch["K"] = np.ascontiguousarray(eri[np.ix_(Pr, Sr, Sr, Pr)].astype(np.float64)
                                           .transpose(0, 1, 3, 2).reshape(nP * nS, nP * nS))
            # coupling to 1p: (im|jl) as matrix [(i,j,l), m]
            ch["W"] = np.ascontiguousarray(eri[np.ix_(Pr, self.orbs, Pr, Sr)].astype(np.float64)
                                           .transpose(0, 2, 3, 1).reshape(nP * nP * nS, n1))
            self.channels.append(ch)
        self.zero_isolated = zero_isolated

    # -- helpers -------------------------------------------------------------------------------------------
    @staticmethod
    def _J(Jm, X, nP, nS):
        """sum_ok A[(i,l),(o,k)] X[j,o,k] -> [i,j,l]; X has shape (nP, nP, nS, B)"""
        B = X.shape[3]
        Xr = X.transpose(1, 2, 0, 3).reshape(nP * nS, nP * B)                # [(o,k),(j,B)]
        return (Jm @ Xr).reshape(nP, nS, nP, B).transpose(0, 2, 1, 3)        # [i,j,l,B]

    def _matmat(self, Xin):
        Xin = np.asarray(Xin, dtype=np.float64)
        if Xin.ndim == 1:
            Xin = Xin[:, None]
        n, B = self.n, Xin.shape[1]
        Y = np.zeros_like(Xin)
        b = self.blocks
        if "e1p" in b:
            Y[:n] = self.eps[self.orbs][:, None] * Xin[:n]
        x1p = Xin[:n]
        y1p = np.zeros((n, B))
        r2, r3 = np.sqrt(0.5), np.sqrt(3.0)
        for ch in self.channels:
            nP, nS, P = ch["nP"], ch["nS"], ch["P"]
            ii, jj, ll, dg = ch["ii"], ch["jj"], ch["ll"], ch["diag"]
            pos1 = n + 2 * ch["t"]
            pos2 = pos1 + 1
            x1, x2 = Xin[pos1], Xin[pos2]
            # D1 amplitudes -> symmetric tensor X1 (includes s_mo and the 1/2 for the two orderings)
            c1 = np.where(dg, r2, 0.5)[:, None]
            X1 = np.zeros((nP, nP, nS, B))
            X1[ii, jj, ll] = c1 * x1
            X1[jj, ii, ll] = c1 * x1
            # D2 amplitudes -> antisymmetric tensor X2 (D2 with i = j does not exist)
            nd = ~dg
            X2 = np.zeros((nP, nP, nS, B))
            X2[ii[nd], jj[nd], ll[nd]] = 0.5 * x2[nd]
            X2[jj[nd], ii[nd], ll[nd]] = -0.5 * x2[nd]
            y1 = np.zeros((len(ii), B))
            y2 = np.zeros((len(ii), B))
            if "e3p" in b:
                y1 += ch["e3"][:, None] * x1
                y2 += np.where(dg & self.zero_isolated, 0.0, ch["e3"])[:, None] * x2
            s_ij = np.where(dg, r2, 1.0)[:, None]
            need1 = "D1D1" in b or "D1D2" in b
            need2 = "D2D2" in b or "D1D2" in b
            if need1:
                K1 = self._J(ch["K"], X1, nP, nS)
            if need2:
                K2 = self._J(ch["K"], X2, nP, nS)
            if "D1D1" in b:
                Xp = np.zeros((len(ch["Lp"]), nS, B))
                Xp[ch["pid"], ll] = c1 * x1
                T1 = (ch["Lp"] @ Xp.reshape(len(Xp), nS * B)).reshape(len(Xp), nS, B)
                Z = 2.0 * self._J(ch["J"], X1, nP, nS) - K1
                F = -Z - Z.transpose(1, 0, 2, 3)
                y1 += s_ij * P * (F[ii, jj, ll] + 2.0 * T1[ch["pid"], ll])
            if "D2D2" in b:
                Z = 2.0 * self._J(ch["J"], X2, nP, nS) - 3.0 * K2
                F = Z - Z.transpose(1, 0, 2, 3)
                y2_ = F[ii, jj, ll]
                if len(ch["Lm"]):
                    Xm = np.zeros((len(ch["Lm"]), nS, B))
                    Xm[ch["qid"][nd], ll[nd]] = 0.5 * x2[nd]
                    T2 = (ch["Lm"] @ Xm.reshape(len(Xm), nS * B)).reshape(len(Xm), nS, B)
                    y2_ = y2_ + 2.0 * T2[ch["qid"], ll]
                y2 += np.where(dg, 0.0, P)[:, None] * y2_
            if "D1D2" in b:
                y1 += s_ij * P * r3 * (K2 + K2.transpose(1, 0, 2, 3))[ii, jj, ll]
                y2 += np.where(dg, 0.0, P)[:, None] * r3 * (K1.transpose(1, 0, 2, 3) - K1)[ii, jj, ll]
            if "wing" in b:
                Wx = (ch["W"] @ x1p).reshape(nP, nP, nS, B)                       # sum_m (im|jl) x_m
                Wt = Wx.transpose(1, 0, 2, 3)
                y1 += s_ij * r2 * (Wx + Wt)[ii, jj, ll]
                y2 += np.where(dg, 0.0, np.sqrt(1.5))[:, None] * (Wx - Wt)[ii, jj, ll]
                y1p += ch["W"].T @ (np.sqrt(2.0) * X1 + np.sqrt(6.0) * X2).reshape(nP * nP * nS, B)
            Y[pos1] = y1
            Y[pos2] = y2
        Y[:n] += y1p
        return Y

    def _matvec(self, x):
        return self._matmat(np.asarray(x).reshape(-1, 1)).ravel()

    def _rmatvec(self, x):
        return self._matvec(x)          # symmetric

    def _adjoint(self):
        return self

    def orbitalClasses(self, tol=1e-9):
        """
        Symmetry classes of the orbitals, found from the integrals without point-group input: (pq|rr) and
        (pr|qr) vanish by symmetry unless p and q transform alike, so orbitals connected by such an integral larger
        than tol * max|(pq|rs)| are in the same class. For an abelian point group the classes are the irreducible
        representations; for an atom they are at least the parities. (Returns an int label per orbital.)
        """
        eri = self.eri
        d = np.arange(self.nBas)
        M = (np.abs(eri[:, :, d, d]).max(axis=2)                       # max_r |(pq|rr)|
             + np.abs(np.einsum("prqr->pqr", eri)).max(axis=2))        # max_r |(pr|qr)|
        graph = sp_sparse.csr_matrix(M > tol * np.abs(eri).max())
        _, labels = sp_csgraph.connected_components(graph, directed=False)
        return labels

    def couplingBlocks(self, tol=1e-9, seed=0):
        """
        Independent blocks of the operator (symmetry blocks), found without building the matrix.
        Basis states are grouped by the symmetry classes of their orbitals (`orbitalClasses`): the one-particle
        state m by class(m), both spin-adapted states of a configuration (i,j,l) by (class(i), class(j), class(l)).
        One product of the operator with a random vector per group shows which groups are coupled; the connected
        groups form the independent blocks. Blocks without one-particle states do not contribute to the spectrum
        and are dropped.

        Returns:
            list of (states, orbitals): sorted basis indices of a block and the one-particle states (basis indices
            0..n-1) it contains
        """
        n = self.n
        cls = self.orbitalClasses(tol)
        t = self.triples
        key1 = [("1", int(cls[o])) for o in self.orbs]
        key3 = [("3", int(cls[a]), int(cls[b]), int(cls[c])) for a, b, c in t]
        keys = sorted(set(key1) | set(key3))
        kid = {k: i for i, k in enumerate(keys)}
        group = np.empty(self.shape[0], dtype=np.int64)
        group[:n] = [kid[k] for k in key1]
        g3 = np.array([kid[k] for k in key3], dtype=np.int64)
        group[n::2] = g3
        group[n + 1::2] = g3
        nb = len(keys)
        X = np.zeros((self.shape[0], nb))
        X[np.arange(self.shape[0]), group] = np.random.default_rng(seed).standard_normal(self.shape[0])
        Y = self._matmat(X)
        S = np.zeros((nb, nb))
        np.add.at(S, group, Y ** 2)
        S = np.sqrt(S)
        A = (S > tol * S.max()) | (S.T > tol * S.max()) | np.eye(nb, dtype=bool)
        _, comp = sp_csgraph.connected_components(sp_sparse.csr_matrix(A), directed=False)
        blocks = []
        for c in np.unique(comp):
            states = np.flatnonzero(comp[group] == c)
            orbitals = states[states < n]
            if orbitals.size:
                blocks.append((states, orbitals))
        return blocks

    def restrict(self, states):
        """
        The operator restricted to the basis states `states` (sorted; for each configuration both its D1 and D2
        state or neither), as a new `MCDEOperator` whose basis is these states in the same order.
        """
        states = np.asarray(states, dtype=np.int64)
        n = self.n
        orbs = self.orbs[states[states < n]]
        t3 = (states[states >= n] - n) // 2
        t3 = np.unique(t3)
        return MCDEOperator(self.mo_en, self.eri, self.nO, self.triples[t3], zero_isolated=self.zero_isolated,
                            blocks=self.init_blocks, virtual_shift=self.virtual_shift, one_particle=orbs)

    def toarray(self, chunk=256):
        """Dense matrix, built column block by column block (for testing small systems)."""
        N = self.shape[0]
        out = np.empty((N, N))
        for c in range(0, N, chunk):
            E = np.zeros((N, min(chunk, N - c)))
            E[c + np.arange(E.shape[1]), np.arange(E.shape[1])] = 1.0
            out[:, c:c + E.shape[1]] = self._matmat(E)
        return out


# np.random.seed(42)

#%% the class

class MCDE():
    """
    Main class for (3,1)-MCDE calculations.
    
    Parameters:
       nBas:
         number of spatial orbitals (int)
       nO:
         number of occupied spatial orbitals (int)
       erimo:
         two-electron repulsion integrals in molecular orbital basis (np.array)
       verbose:
         verbosity, standard is 0 (int)

    
    
    Attributes:
       zero_tol : float
           Threshold below which matrix elements in the effective Hamiltonian
           are treated as zero.

       zero_tol_evals : float
           Threshold below which eigenvalues are treated as zero.

       lanczos_tol : float
           Convergence tolerance for the Lanczos algorithm.

       remove_single_values : bool
           If ``True``, isolated diagonal elements are removed from the
           effective Hamiltonian.

       lanczos : bool
           If ``True``, use the Lanczos algorithm for diagonalization.

       exactDiag : bool
           If ``True``, perform exact diagonalization.

       spinOptimized : bool
           If ``True``, perform a spin-optimized calculation.

       fullCalculation : bool
           If ``True``, construct the full double-basis Hamiltonian.

       secondBorn : bool
           If ``True``, perform a Second-Born calculation.

       mcde : bool
           If ``True``, perform an MCDE calculation.

       do_sparse : bool
           If ``True``, force the use of sparse matrix methods.

       do_auto_sparse : bool
           If ``True``, automatically switch to the sparse implementation
           when the basis size exceeds ``do_auto_sparse_basis_threshold``.

       do_auto_sparse_basis_threshold : int
           Basis-size threshold above which the sparse implementation is
           automatically selected when ``do_auto_sparse`` is enabled.

       data_type_sparse : numpy.dtype
           Numerical precision used for sparse matrix calculations.

       reduce_evecs_to_1body : bool
           If ``True``, discard the three-particle component of the
           eigenvectors after diagonalization, retaining only the
           one-particle contribution.

       sparse_tol : float
           Threshold below which matrix elements are omitted during sparse
           effective Hamiltonian construction.

       shift_virtual_energy : float
           Energy shift applied to virtual orbitals in the three-particle
           block of the effective Hamiltonian.

       kernel_run : bool
           Indicates whether the kernel calculation has been executed.

    """
    # object saving the three and one body part of matrix
    class Nspace():
        
        def __init__(self,d1,d3):
            self.d1=d1
            self.d3=d3
            
        def v(self,n):
            if n>=len(self.d1):
                return self.d3[n-len(self.d1)]
            return self.d1[n]
        
        def stats(self):
            print("1-particle length: "+str(len(self.d1)))
            print("3-particle length: "+str(len(self.d3)))
            print("total length: "+str(len(self.d1)+len(self.d3)))
            
        def translateToAOLabels(self,n,ao_labels):
            vec=self.v(n)
            if isinstance(vec,np.ndarray):
                a=ao_labels[vec[0]]
                b=ao_labels[vec[1]]
                c=ao_labels[vec[2]]
                
                return "{"+a+", "+b+", "+c+"}"
            return ao_labels[vec]
        
        def returnNumLabels(self,n):
            vec=self.v(n)
            if isinstance(vec,np.ndarray) or isinstance(vec,list):
                a=str(vec[0])
                b=str(vec[1])
                c=str(vec[2])
                
                return "{"+a+", "+b+", "+c+"}"
            return str(vec)
                
                
            
    
    class AuxillaryFunctions():
        
        #def __init__(self):
        
        @staticmethod
        def eig(matrix):
            return np.linalg.eigh(matrix)
        
        @staticmethod
        def remove_isolated_diagonals(A,spaceObj,remove_single_values):
            if not remove_single_values:
                return A,spaceObj
            A = np.array(A)
            keep = []
            for i in range(A.shape[0]):
                if A[i, i] == 0:
                    keep.append(i)
                else:
                    row = np.copy(A[i, :])
                    col = np.copy(A[:, i])
                    row[i] = 0
                    col[i] = 0
                    if np.any(row) or np.any(col):
                        keep.append(i)
            # Keep only rows and columns that are not isolated diagonals
            A_new = A[np.ix_(keep, keep)]
            
            
            d1=[]
            d3=[]
            #spaceObj.stats()
            for x in keep:
                if x>=len(spaceObj.d1):
                    d3.append(spaceObj.v(x))
                else:
                    d1.append(spaceObj.v(x))
            return A_new, MCDE.Nspace(np.array(d1), np.array(d3))
        
        @staticmethod
        def remove_isolated_diagonals_sparse(A,spaceObj,remove_single_values):
            if not remove_single_values:
                return A,spaceObj
            # Step 1: Count nonzeros per row and per column
            row_nnz = np.diff(A.indptr)           # CSR: number of nonzeros per row
            col_nnz = np.diff(A.tocsc().indptr)  # CSC: number of nonzeros per column
            
            # Step 2: Identify diagonal indices
            diag_idx = np.arange(A.shape[0])
            
            # Step 3: Mask for diagonals that are isolated
            isolated_diag_mask = (row_nnz == 1) & (col_nnz == 1)
            
            # Step 4: Zero out isolated diagonals
            A[diag_idx[isolated_diag_mask], diag_idx[isolated_diag_mask]] = 0
            
            # Step 5: Remove stored zeros
            A.eliminate_zeros()
            
            # print("bing")
            d1=[]
            d3=[]
            #spaceObj.stats()
            for x,v in enumerate(isolated_diag_mask):
                if v:
                    continue
                if x>=len(spaceObj.d1):
                    d3.append(spaceObj.v(x))
                else:
                    d1.append(spaceObj.v(x))
                    
            # print(len(isolated_diag_mask))
            return A,MCDE.Nspace(np.array(d1), np.array(d3))
            
    def __init__(self,nBas,nO,moEn,erimo,verbose=0):
       
        
        self.starttime=time.perf_counter() # start time of MCDE object initialization
        self.intermediatetime=self.starttime # intermediate time will be changed on all self.timed callups
        
        self.verbose=verbose # verbosity level
        
        self.verbose1("_________________________")
        self.verbose1(" _      ____  ____  _____")
        self.verbose1("/ \\__/|/   _\\/  _ \\/  __/")
        self.verbose1("| |\\/|||  /  | | \\||  \\  ")
        self.verbose1("| |  |||  \\__| |_/||  /_ ")
        self.verbose1("\\_/  \\|\\____/\\____/\\____\\")
        self.verbose1("      v3120                 ")
        self.verbose1("_________________________")

        
        self.zero_tol=1e-10 #when values should be set to zero in the effective Hamiltonian
        self.zero_tol_evals=1e-16 #when values should be set to zero in the eigenvalues
        self.lanczos_tol=1e-12 #tolerance of Lanczos convergence
        self.remove_single_values=True #removes isolated diagonals from effective Hamiltonian
        self.lanczos=False # do lanczos algorithm
        self.exactDiag=True # do exact diagonalization
        self.spinOptimized=True # do a spinoptimized calculation
        self.fullCalculation=False # do the full double basis hamiltonian
        self.secondBorn=False # compute SB calculation
        self.mcde=True # compute MCDE calculation
        self.do_sparse=False
        self.do_auto_sparse=True # does sparse spinoptimized if the basis size is bigger than a threshold
        self.do_auto_sparse_basis_threshold=3000 # if the spin optimized basis is larger than 3000, the sparse method will be used if do_auto_sparse is set to true
        self.data_type_sparse=np.float64 # precision for the sparse matrix approach

        self.chunk_sparse=False #use the spinAdaptedMCDESparseChunks function if True, otherwise the spinAdaptedMCDESparse function
        self.reduce_evecs_to_1body=False # discards the 3particle part of the eigenvectors, as they are not needed for the calculation of the spectrum
        self.sparse_tol=1e-8 #put values to zero in eff hamiltonian sparse algorithm when smaller than that
        
        self.shift_virtual_energy = 0 #energy shift in virtual energies in the body
        
        self.kernel_run=False # did you run the kernel?
        
        #self.mo_coeff = mocoeff
        self.mo_en = moEn # molecular energies from noninteracting starting point
        self.eri_mo = erimo # two-electron integrals from noninteracting starting point
        self.eri_mo_gabi =self.eri_mo.transpose((0,2,3,1)) # two-electron integrals from noninteracting starting point in internal notation
        self.eri_mo_W = None # two-electron integrals of screened Coulomb potential W from noninteracting starting point
        self.eri_mo_gabi_W=None # two-electron integrals of screened Coulomb potential W from noninteracting starting point in internal notation
        if self.eri_mo_W is not None:
            self.eri_mo_gabi_W=self.eri_mo_W.transpose((0,2,3,1))
        self.nO = nO # number of occupied spatial orbitals
        self.nBas = nBas # number of spatial orbitals
        self.nV= nBas-nO # number of virtual spatial orbitals
        
        estimate=int(2*int(self.nV*self.nO*(self.nO+1)/2+self.nO*self.nV*(self.nV+1)/2)-2*self.nO*self.nV+self.nBas)
        
        self.estimate_spin_opt_ham = estimate # estimation of size of the spin-adapted effective Hamiltonian
        
        self.verbose2("Estimated size of spin Opt Hamiltonian basis: " + str(estimate))
        
        self.verbose4("nBas: "+str(nBas))
        self.verbose4("nO: "+str(self.nO))
        self.verbose4("nV: "+str(self.nV))
        
        self.iterations=max(int(estimate*.75),100) #lanczos iterations
        
        self.compare=[] # 
        self.compareshoulder=[] #
        
    
    # cut corners everywhere
    def sparkurs(self):
        """
        Calling this function shuts of the exact Diagonalization, puts the datatype of floats to 32 bits,
        and does the spin-adapted effective Hamiltonian.
        Thus the calculation of the effective Hamiltonian gets fast.
        """
        self.exactDiag=False
        self.data_type_sparse=np.float32
        self.do_sparse=True

    def status(self):
        self.verbose2("kernel start")
        self.verbose2(f"MCDE? {self.mcde}") # compute MCDE calculation
        self.verbose2(f"Second Born? {self.secondBorn}") # compute SB calculation
        self.verbose3(f"Spin Adapted Ham? {self.spinOptimized}") # do a spinoptimized calculation
        self.verbose3(f"Remove isolated diagonals from spin adapted Ham? {self.remove_single_values}") #removes isolated diagonals from effective Hamiltonian
        self.verbose3(f"Full eff Ham? {self.fullCalculation}") # do the full double basis hamiltonian
        self.verbose3(f"Effective Hamiltonian tolerance: {self.zero_tol}") #when values should be set to zero in the effective Hamiltonian
        
        if self.shift_virtual_energy != 0:
            self.verbose3(f"Shift of 3p virtual QP: {self.shift_virtual_energy}")
        
        if self.lanczos:
            self.verbose3(f"Lanczos algorithm? {self.lanczos}") # do lanczos algorithm
            self.verbose3(f"Lanczos convergence: {self.lanczos_tol}")#tolerance of Lanczos convergence
        
        if self.exactDiag:
            self.verbose3(f"Exact diagonalization? {self.exactDiag}") # do exact diagonalization
            self.verbose3(f"Eigenvalue tolerance: {self.zero_tol_evals}") #when values should be set to zero in the eigenvalues
            self.verbose3(f"Reduce eigenvectors to 1body part: {self.reduce_evecs_to_1body}") #only one body part needed for plotting
        
        if self.do_auto_sparse:
            if self.do_auto_sparse_basis_threshold<self.estimate_spin_opt_ham:
                self.do_sparse=True
                self.verbose3(f"Sparse method activated since basis size {self.estimate_spin_opt_ham} is larger than threshold {self.do_auto_sparse_basis_threshold}")
            else:
                self.verbose3(f"Sparse method: {self.do_sparse}")
        if self.do_sparse:
            self.verbose3(f"Sparse tolerance: {self.sparse_tol}")
            self.verbose3(f"sparse matrix datatype: {self.data_type_sparse}")
        
                
    def saveMCDE(self,filename=None):
        """
        Saves the MCDE class object as `filename`.npz. If no `filename`
        is given, the current time is taken as a file name.

        The MCDE class object can be loaded with `loadMCDE()`.

        It is useful for storing calculations like the effective Hamiltonian.

        Parameters:
           filename:
             file name in which the MCDE object is saved. Saves it as `filename`.npz. (string)
        
        Returns:
           None
             
        Notes:
           Usage: `MCDE31.MCDE.saveMCDE(filename)`.
        
        See Also:
            -loadMCDE:
            Loads an MCDE object as "filename.npz".
        """
        if filename is None:
            filename=str(time.time())
        np.savez(filename+".npz",mcde=self)
        self.verbose2("MCDE object saved to " + filename+".npz")
    
    @staticmethod        
    def loadMCDE(filename):
        """
        Loads the MCDE class object saved in `filename`.npz.

        The MCDE class object can be saved with `saveMCDE()`.

        It is useful for storing calculations like the effective Hamiltonian.

        Parameters:
           filename:
             file name in which the MCDE object is saved. File name ends with .npz  (string)
        
        Returns:
           object:
             MCDE class.

        Notes:
           Usage: `object = MCDE31.MCDE.loadMCDE(filename)`.
        
        See Also:
            -saveMCDE:
            Saves an MCDE object as "filename.npz".
        """
        data = np.load(filename+".npz", allow_pickle=True)
        print("MCDE object loaded from " + filename+".npz")
        return data['mcde'].item()                

    
    def c2g(self,ind):
        """
        Returns switched indices in the chemist's notation
        to Gabi's notation.

        Chemist's notation follows the two-integral repulsion integral
        definition of

        \[
        (ij|kl) = \\int\\text{d}x_1\\text{d}x_2\\phi^\\ast_i(x_1)\\phi_j(x_1)\\phi^\\ast_k(x_2)\\phi_l(x_2)v_c(r_1,r_2),
        \]

        whereas Gabi's notation follows

        \[
        <ik|lj> = \\int\\text{d}x_1\\text{d}x_2\\phi^\\ast_i(x_1)\\phi^\\ast_k(x_2)\\phi_l(x_2)\\phi_j(x_1)v_c(r_1,r_2).
        \]

        Parameters:
           ind:
             Indices to be switched. (int)
        
        Returns:
           int array:
             Array of switched indices.
             
        
        See Also:
            -g2c:
            Switch Gabi's to chemist's notation.
        """
        return [ind[0],ind[2],ind[3],ind[1]]        
    def g2c(self,ind):
        """
        Returns switched indices in Gabi's notation
        to chemist's notation.

        Chemist's notation follows the two-integral repulsion integral
        definition of

        \[
        (ij|kl) = \\int\\text{d}x_1\\text{d}x_2\\phi^\\ast_i(x_1)\\phi_j(x_1)\\phi^\\ast_k(x_2)\\phi_l(x_2)v_c(r_1,r_2),
        \]

        whereas Gabi's notation follows

        \[
        <ik|lj> = \\int\\text{d}x_1\\text{d}x_2\\phi^\\ast_i(x_1)\\phi^\\ast_k(x_2)\\phi_l(x_2)\\phi_j(x_1)v_c(r_1,r_2).
        \]

        Parameters:
           ind:
             Indices to be switched. (int)
        
        Returns:
           int array:
             Array of switched indices.
             
        
        See Also:
            -c2g:
            Switch chemist's to Gabi's notation.
        """
        return [ind[0],ind[3],ind[1],ind[2]]     
    
    def verbose1(self,txt):
        """
        Prints a message if `verbosity` is at least 1.

        Parameters:
           txt:
             The message to print out. (string)
        
        Returns:
           None
             
        
        See Also:
           -verbose2, verbose3, verbose4:
           Prints messages based on `verbosity` level set.

           -timed:
           Like verbose but with intermediary time.
        """
        if self.verbose >= 1:
            print(txt)
    
    def verbose2(self,txt):
        """
        Prints a message if `verbosity` is at least 2.

        Parameters:
           txt:
             The message to print out. (string)
        
        Returns:
           None
             
        
        See Also:
           -verbose1, verbose3, verbose4:
           Prints messages based on `verbosity` level set.

           -timed:
           Like verbose but with intermediary time.
        """
        if self.verbose >= 2:
            print(txt)
    
    def verbose3(self,txt):
        """
        Prints a message if `verbosity` is at least 3.

        Parameters:
           txt:
             The message to print out. (string)
        
        Returns:
           None
             
        
        See Also:
           -verbose1, verbose2, verbose4:
           Prints messages based on `verbosity` level set.

           -timed:
           Like verbose but with intermediary time.
        """
        if self.verbose >= 3:
            print(txt)
    
    def verbose4(self,txt):
        """
        Prints a message if `verbosity` is at least 4.

        Parameters:
           txt:
             The message to print out. (string)
        
        Returns:
           None
             
        
        See Also:
           -verbose1, verbose2, verbose3:
           Prints messages based on `verbosity` level set.

           -timed:
           Like verbose but with intermediary time.
        """
        if self.verbose >= 4:
            print(txt)
    
    def timed(self,txt,verbosity):
        """
        Calling this function prints a timestamp of the format
        (`txt` took $t$ seconds), where $t$ is the time in seconds, since
        last call of timed, or the beginning of the class call.

        Parameters:
           txt:
             The message to print out. (string)
           verbosity:
             At which verbosity level the message gets printed. (int)

        Returns:
           None
             
        
        See Also:
           -verbose1, verbose2, verbose3, verbose4:
           Prints messages based on `verbosity` level set.
        """
        laps=time.perf_counter()
        elapsed=laps-self.intermediatetime
        self.intermediatetime=laps
        if self.verbose >= verbosity:
            print("\n")
            print(txt + f" took {elapsed:.2f} seconds")
            print("\n")
    
    def sigma_mo_gabi(self,i,k,o,m):
        """
        Returns the two-electron repulsion integral in the Gabi format.
        
        Parameters:
           i,k,o,m:
             indices of the one-particle states. (int)

        Returns:
           float:
             the two-electron repulsion integral.
        
        See Also:
           -eri_mo_gabi_W:
           two-electron repulsion integral in the Gabi format.
        """
        # return self.eri_mo_gabi[i,k,o,m]-self.eri_mo_gabi[i,k,m,o]
        return self.eri_mo_gabi[i,k,o,m]
    
    def sigma_mo_gabi_W(self,i,k,o,m):
        """
        Returns the two-electron repulsion integral based on W in the Gabi format.
        
        Parameters:
           i,k,o,m:
             indices of the one-particle states. (int)

        Returns:
           float:
             the two-electron repulsion integral based on W.
        
        See Also:
           -eri_mo_gabi_W:
           two-electron repulsion integral based on W in the Gabi format.
        """
        # return self.eri_mo_gabi[i,k,o,m]-self.eri_mo_gabi[i,k,m,o]
        return self.eri_mo_gabi_W[i,k,o,m]

    # for sparse use single basis
    def virtualShift(self,index):
        """
        If `index` belongs to a virtual spatial orbital, the function
        returns `self.shift_virtual_energy`, the virtual one-particle energy shift in the effective Hamiltonian
        three-particle part.
        
        Parameters:
            index:
              index of the one-particle state. (int)

        Returns:
            float:
              the shift in virtual energy if the index belongs to a virtual one-particle energy.
        
        See Also:
            -shif_virtual_energy:
            Energy shift of virtual energy.
        """
        if index<self.nO:
            return 0
        return self.shift_virtual_energy
    
    def sqrt(self,x):
        """
        Numpy `sqrt()` function returning value as `self.data_type_sparse`.
        
        Parameters:
           x:
             float

        Returns:
           float:
             sqrt(x)
        
        See Also:
           -data_type_sparse:
           Numpy datatype for floats used in calculations.
        """
        return np.sqrt(x).astype(self.data_type_sparse)
#%% ordering the BSE kernels and creating the G03 space    
    
    def vbar(self):
        """
        Construct the two-particle self-energy (BSE kernels) in RPAx in
        the spin-orbital basis.

        This method transforms the molecular-orbital electron repulsion
        integrals stored in `self.eri_mo_gabi` into the corresponding
        spin-orbital two-particle self-energy. The resulting tensor includes
        the spin-selection rules and antisymmetrization required for
        the construction of the MCDE effective Hamiltonian.

        The spatial molecular orbital indices are expanded into
        spin-orbital indices according to

        \[
        p_{\mathrm{spin}} = 2p + \sigma_p,
        \]

        where $p$ denotes the spatial orbital index and
        $\sigma_p \in \{0,1\}$ denotes the spin index.

        The antisymmetrized interaction is constructed according to

        \[
        \\overline{v}_\{\mu\lambda\sigma\\nu\}
        =
        \delta_{\mathrm{spin}}
        [
        (\mu\lambda|\sigma\\nu)
        \delta_{\mathrm{spin},1}
        -
        (\mu\lambda|\\nu\sigma)
        \delta_{\mathrm{spin},2}
        ],
        \]

        where the spin-selection factors are defined as

        \[
        \delta_{\mathrm{spin},1}
        =
        \\begin{cases}
        1 & \sigma_\mu=\sigma_\\nu
        \\text{ or } \sigma_\lambda=\sigma_\sigma,\\\\
        0 & \\text{otherwise},
        \\end{cases}
        \]

        \[
        \delta_{\mathrm{spin},2}
        =
        \\begin{cases}
        1 & \sigma_\mu=\sigma_\sigma
        \\text{ or } \sigma_\lambda=\sigma_\\nu,\\\\
        0 & \\text{otherwise},
        \\end{cases}
        \]

        and

        \[
        \delta_{\mathrm{spin}}
        =
        \\begin{cases}
        1 & \sigma_\mu+\sigma_\\nu+
        \sigma_\lambda+\sigma_\sigma
        \\text{ is even},\\\\
        0 & \\text{otherwise}.
        \\end{cases}
        \]

        The resulting tensor is stored using the index ordering
        `[mu2, la2, si2, nu2]`, consistent with the Gabi ordering
        of the electron repulsion integrals.

        Parameters:
            None

        Returns:
            vout:
                two-particle self-energy in RPAx tensor in the
                spin-orbital basis. Its four dimensions correspond to
                the spin-orbital indices $(\mu,\lambda,\sigma,\\nu)$.
                (numpy.ndarray)

        Notes:
            The size of the resulting tensor is

            \[
            (2N_{\mathrm{Bas}})^4,
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial
            molecular orbitals.

            The tensor is constructed by explicitly iterating over all
            spatial orbital and spin combinations.

            The spin-orbital indices are generated by assigning two
            spin states to each spatial orbital.

            The returned tensor contains the two-particle self-energy in RPAx and is subsequently used in the construction
            of the three-particle self-energy.

            Matrix elements with absolute values larger than $10^{-5}$
            are printed when `self.verbose >= 4`.

        See Also:
            -vbarOnTheSpot :
            Calculates an individual two-particle self-energy in RPAx matrix
            element without constructing the complete four-dimensional
            tensor.

            -g3sigma :
            Constructs the full three-particle self-energy tensor using
            the two-particle self-energy in RPAx.
        """
        vout=np.zeros((self.nBas*2,self.nBas*2,self.nBas*2,self.nBas*2))
        self.verbose4("Vout calculation")
        for spinmu in range(2):
            for spinnu in range(2):
                for spinla in range(2):
                    for spinsi in range(2):
                        for mu in range(self.nBas):
                            for nu in range(self.nBas):
                                for la in range(self.nBas):
                                    for si in range(self.nBas):
                                        mu2 = (mu) * 2 
                                        nu2 = (nu) * 2 
                                        la2 = (la) * 2 
                                        si2 = (si) * 2 
                                        
                                        mu2 += 1 if (spinmu == 1) else 0
                                        nu2 += 1 if (spinnu == 1) else 0
                                        la2 += 1 if (spinla == 1) else 0
                                        si2 += 1 if (spinsi == 1) else 0
                                        
                                        spinmatch1 = 0.0
                                        spinmatch2 = 0.0
                                        spintotalmatch = 0.0
                                        
                                        if ((spinmu==spinnu) or (spinla == spinsi)):
                                            spinmatch1 = 1.0
                                        if ((spinmu==spinsi) or (spinla == spinnu)):
                                            spinmatch2 = 1.0
                                        
                                        spinsum = spinmu + spinnu + spinla + spinsi
                                        if (spinsum % 2 == 0):
                                            spintotalmatch = 1.0
                                            
                                        #chemists: 1234 -> physi 1324 -> gabi 1342
                                        vout[mu2,la2,si2,nu2]=spintotalmatch * (self.eri_mo_gabi[mu,la,si,nu]*spinmatch1 - self.eri_mo_gabi[mu,la,nu,si]*spinmatch2)
                                        
                                        if (abs(vout[mu2,la2,si2,nu2])>1e-5 and self.verbose>=4):
                                            self.verbose4('%4d %4d %4d %4d      %.5f'%(mu2,la2,si2,nu2,vout[mu2,la2,si2,nu2]))
        return vout
    
    
    def vbarOnTheSpot(self,mu2,la2,si2,nu2):
        """
        Calculate an individual matrix element of the two-particle self-energy in RPAx in the spin-orbital basis.

        This method evaluates a single element of the two-particle self-energy in RPAx
        without constructing the complete tensor.
        It uses the molecular-orbital electron repulsion integrals
        stored in `self.eri_mo_gabi` and applies the same spin-selection
        rules and antisymmetrization as `vbar`.

        The spin-orbital indices are converted into spatial orbital
        indices and spin indices according to

        \[
        p = \\text{Floor}[\\frac{p_2}{2}],
        \qquad
        \sigma_p = p_2 \\text{ mod } 2,
        \]

        where $p_2$ denotes the spin-orbital index, $p$ the spatial
        orbital index, and $\sigma_p$ the corresponding spin index.

        The antisymmetrized interaction matrix element is calculated as

        \[
        \overline{v}_{\mu\lambda\sigma\\nu}
        =
        \delta_{\mathrm{spin}}
        [
        (\mu\lambda|\sigma\\nu)
        \delta_{\mathrm{spin},1}
        -
        (\mu\lambda|\\nu\sigma)
        \delta_{\mathrm{spin},2}
        ].
        \]

        The spin-selection factors ensure that only spin-compatible
        interaction matrix elements contribute.

        Parameters:
            mu2:
                Spin-orbital index of the first orbital, $\mu$.
                (int)

            la2:
                Spin-orbital index of the second orbital, $\lambda$.
                (int)

            si2:
                Spin-orbital index of the third orbital, $\sigma$.
                (int)

            nu2:
                Spin-orbital index of the fourth orbital, $\\nu$.
                (int)

        Returns:
            vbar:
                two-particle self-energy in RPAx matrix element
                for the specified spin-orbital indices. (float)

        Notes:
            The method uses the same spin-selection rules and integral
            ordering as `vbar`.

            Unlike `vbar`, this method calculates only one interaction
            matrix element and does not allocate or construct the
            complete four-dimensional interaction tensor.

            This implementation is useful when individual interaction
            elements are required without storing the full tensor.

        See Also:
            -vbar :
            Constructs the complete two-particle self-energy in RPAx tensor in the spin-orbital basis.

            -g3sigma :
            Uses the two-particle self-energy in RPAx to construct
            the three-particle self-energy.
        """
        mu=mu2//2
        la=la2//2
        nu=nu2//2
        si=si2//2
        
        
        spinmu=mu2%2
        spinla=la2%2
        spinnu=nu2%2
        spinsi=si2%2
        
        spinmatch1 = 0.0
        spinmatch2 = 0.0
        spintotalmatch = 0.0
        
        if ((spinmu==spinnu) or (spinla == spinsi)):
            spinmatch1 = 1.0
        if ((spinmu==spinsi) or (spinla == spinnu)):
            spinmatch2 = 1.0
        
        spinsum = spinmu + spinnu + spinla + spinsi
        if (spinsum % 2 == 0):
            spintotalmatch = 1.0
        
        return spintotalmatch * (self.eri_mo_gabi[mu,la,si,nu]*spinmatch1 - self.eri_mo_gabi[mu,la,nu,si]*spinmatch2)
    
    def g03spaceSelection(self):
        """
        Generate the three-particle configuration space used for the
        construction of the MCDE effective Hamiltonian.

        This method constructs the three-particle basis by iterating
        over all spin-orbital indices and selecting configurations
        according to the occupation-dependent selection rules.

        The three-particle configurations are represented by three
        spin-orbital indices $(i,j,l)$, where $i$ and $j$ correspond
        to the two particle indices and $l$ corresponds to the
        occupied orbital associated with the removed electron.

        The indices are restricted according to the condition

        \[
        i > j,
        \]

        which avoids duplicate configurations arising from exchanging
        the first two indices.

        The occupation factors are defined as

        \[
        f_p =
        \\begin{cases}
        1 & p < 2N_{\mathrm{occ}},\\\\
        0 & p \geq 2N_{\mathrm{occ}},
        \\end{cases}
        \]

        where $N_{\mathrm{occ}}$ is the number of occupied spatial
        molecular orbitals.

        A configuration $(i,j,l)$ is included if

        \[
        (f_i-f_l)(f_j-f_l) \\neq 0.
        \]

        This condition selects configurations in which both particle
        indices have occupations different from that of the removed
        orbital.

        Parameters:
            None

        Returns:
            space:
                List containing the selected three-particle
                spin-orbital configurations. Each entry contains
                three indices in the ordering $(i,j,l)$.
                (list)

        Notes:
            The total number of spin-orbitals is

            \[
            N_{\mathrm{spin}} = 2N_{\mathrm{Bas}},
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial
            molecular orbitals.

            The returned configuration space contains only configurations
            satisfying the index-ordering and occupation-dependent
            selection rules.

            The condition $i>j$ prevents duplicate configurations
            under exchange of the first two indices.

            The resulting configuration space is used in the construction
            of the three-particle self-energy and the corresponding
            effective Hamiltonian.

            Selected configurations are printed when
            `self.verbose >= 4`.

        See Also:
            -g3sigma :
            Constructs the full three-particle self-energy tensor using
            the selected configuration space.

            -sigma3shoulder :
            Constructs the coupling between the one-particle and
            three-particle sectors using the selected configuration space.

            -createSecondBornEffectiveHam :
            Constructs the Second-Born effective Hamiltonian using
            the three-particle configuration space.
        """
        self.verbose4("G03 space selection")
        long_ab=np.arange(0,self.nBas*2)
        # rule ijl; i>j and l is occupied MO (electron that needs to be removed)
        space=[]
        for i in long_ab:
            fi=1 if i < self.nO*2 else 0
            for j in long_ab:
                fj=1 if j < self.nO*2 else 0
                if i>j:
                    for l in long_ab: 
                        fl=1 if l < self.nO*2 else 0
                        if (fi-fl)*(fj-fl) != 0:
                            space.append([i,j,l])
                            self.verbose4('%4d %4d %4d'%(i,j,l))
        return space              

#%% For the full effective Hamiltonian, creating the self energy shoulder and the self energy body

    def g3sigma(self):
        self.verbose4("The Sigma3 body")
        sigma3matrix=np.zeros((self.nBas*2,self.nBas*2,self.nBas*2,self.nBas*2,self.nBas*2,self.nBas*2))
        nspace=self.nspace
        for idx in range(len(nspace)):
            [i,j,l] = nspace[idx]
            
            fi = 0 if (i >= self.nO*2) else 1
            fj = 0 if (j >= self.nO*2) else 1
            fl = 0 if (l >= self.nO*2) else 1
            
            for jdx in range(len(nspace)):
                [m,o,k]=nspace[jdx]
                
                dlk = 1 if (l==k) else 0
                dmj = 1 if (m==j) else 0
                dio = 1 if (i==o) else 0
                doj = 1 if (o==j) else 0
                dim = 1 if (i==m) else 0
                
                if ((fi-fl)*(fj-fl)==0):
                    continue
                
                prefac=((1-fi)*(1-fj)*fl-fi*fj*(1-fl))
                lkterm=dlk*self.vout[i,j,o,m]
                mjterm=dmj*self.vout[i,k,l,o]
                ioterm=dio*self.vout[j,k,l,m]
                ojterm=doj*self.vout[i,k,l,m]
                imterm=dim*self.vout[j,k,l,o]
                    
                sigma3matrix[i, j, l, m, o, k]=prefac*(lkterm+mjterm+ioterm-ojterm-imterm)
                if (abs(sigma3matrix[i, j, l, m, o, k])>1e-15):
                    self.compare.append([str(i),str(j),str(l),str(m),str(o),str(k),f"{sigma3matrix[i, j, l, m, o, k]:.4f}"])
                    self.verbose4('%4d %4d %4d %4d %4d %4d      %.5f'%(i,j,l,m,o,k,sigma3matrix[i, j, l, m, o, k]))
                    
        return sigma3matrix
    
    def sigma3shoulder(self):
        self.verbose4("The Sigma3 shoulder")
        sigma3s=np.zeros((self.nBas*2,self.nBas*2,self.nBas*2,self.nBas*2))
        nspace=self.nspace
        for i in range(self.nBas*2):
            for idx in range(len(nspace)):
                [m,o,k] = nspace[idx]
                sigma3s[i, m, o, k]=self.vout[i,k,o,m]
                self.verbose4('%4d %4d %4d %4d      %.5f'%(i,m,o,k,sigma3s[i, m, o, k]))
                if (abs(sigma3s[i, m, o, k])>1e-15):
                    self.compareshoulder.append([str(i),str(m),str(o),str(k),f"{sigma3s[i, m, o, k]:.4f}"])
                    self.verbose4('%4d %4d %4d %4d      %.5f'%(i,m,o,k,sigma3s[i, m, o, k]))
        return sigma3s
    
#%% creating the full effective Hamiltonians

    def createSecondBornEffectiveHam(self):
        """
        Construct the Second-Born effective Hamiltonian in dense matrix format.

        This method constructs the effective Hamiltonian using the Hartree-Fock
        molecular orbital energies and the three-particle self-energy coupling
        elements stored in `self.sigma3s`. The resulting Hamiltonian contains
        the one-particle sector, the three-particle sector, and the coupling
        between them.

        The one-particle energies are generated by duplicating the molecular
        orbital energies for the two spin-orbital states associated with each
        spatial orbital. The three-particle Hartree-Fock energies are calculated
        from the corresponding spin-orbital configurations as

        \[
        E_{abc} = \\epsilon_a + \\epsilon_b - \\epsilon_c,
        \]

        where $\epsilon_a$, $\epsilon_b$, and $\epsilon_c$ are the
        molecular orbital energies associated with the three-particle
        configuration.

        The effective Hamiltonian is assembled in block form,

        \[
        H_{\mathrm{SB}}
        =
        \\begin{pmatrix}
        H_{1p} & \\Sigma_{1p,3p} \\\\
        \\Sigma_{1p,3p}^{\dagger} & H_{3p}
        \\end{pmatrix}
        \]

        where $H_{1p}$ contains the one-particle Hartree-Fock energies,
        $H_{3p}$ contains the three-particle Hartree-Fock energies, and
        $\Sigma_{1p,3p}$ contains the coupling between the one- and
        three-particle sectors.

        The coupling matrix is constructed from the three-particle self-energy
        elements stored in `self.sigma3s`. The three-particle block contains
        only the diagonal Hartree-Fock energies, while the off-diagonal
        one-particle/three-particle coupling is introduced through
        `self.sigma3s`.

        The resulting Hamiltonian is stored internally in `self.heffZ`.

        Parameters:
            None

        Returns:
            matrix:
                Second-Born effective Hamiltonian in dense NumPy array format.
                (numpy.ndarray)

        Notes:
            The size of the resulting Hamiltonian is

            \[
            N_{\mathrm{eff}}
            =
            2N_{\mathrm{Bas}}
            + N_{\mathrm{3p}},
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial molecular
            orbitals and $N_{\mathrm{3p}}$ is the number of three-particle
            configurations stored in `self.nspace`.

            The one-particle sector contains two spin-orbital states per
            spatial orbital.

            The three-particle Hartree-Fock energies are calculated using
            the spin-orbital indices stored in `self.nspace`.

            The method also updates the internal attributes
            `self.e01energies`, `self.e03energies`, and `self.heffZ`.

            Matrix elements with absolute values larger than $10^{-15}$
            are printed when `self.verbose >= 4`.

            The three-particle self-energy contribution to the diagonal
            three-particle block is not included in this construction.

        See Also:
            -OldHeffSB :
            Older implementation of the Second-Born effective Hamiltonian,
            including diagonalization.

            -HeffMCDE :
            Adds the full three-particle self-energy contribution to the
            three-particle block of the Second-Born effective Hamiltonian.

            -HeffSecondBorn :
            Prints the nonzero matrix elements of the Second-Born
            effective Hamiltonian.
        """
        self.verbose4("H effective")
        e01energies=np.zeros((self.nBas*2))
        self.verbose4("writing the double basis hf energies")
        for idx in range(self.nBas*2):
            jdx=int((idx)/2)
            e01energies[idx]=self.mo_en[jdx]
            self.verbose4('%4d   %.5f'%(jdx,self.mo_en[jdx]))
        
        self.verbose4("writing the triple particle hf energies")
        e03energies=[]
        sigmaShoulder=np.zeros((self.nBas*2,len(self.nspace)))
        sigmaBody=np.zeros((len(self.nspace),len(self.nspace)))
        for index,element in enumerate(self.nspace):
            a=element[0]
            b=element[1]
            c=element[2]
            
            e03energies.append(e01energies[a]+e01energies[b]-e01energies[c])
            self.verbose4('%4d %4d %4d   %.5f'%(a,b,c,e03energies[index]))
            
            
            for jdx in range(self.nBas*2):
                sigmaShoulder[jdx,index]=self.sigma3s[jdx,a,b,c]
            
        h03=np.diag(np.concatenate((e01energies,e03energies)))
        
            
        
        selfie=np.block([
            [np.zeros((self.nBas*2,self.nBas*2)),sigmaShoulder],
            [sigmaShoulder.T,sigmaBody]
            ])
        
        self.heffZ=np.add(h03,selfie)
        self.verbose4("Nonzero values of effective Hamiltionian")
        if self.verbose>=4:
            for ii in range(len(self.heffZ)):
                for jj in range(len(self.heffZ)):
                    if (abs(self.heffZ[ii,jj])>1e-15):
                        self.verbose4('%4d %4d      %.5f'%(ii,jj,self.heffZ[ii,jj]))
        
        self.e03energies=e03energies
        self.e01energies=e01energies
        
        return np.add(h03,selfie)
        
    
    def HeffMCDE(self):
        """
        Construct the MCDE effective Hamiltonian by adding the full
        three-particle self-energy contribution to the Second-Born
        effective Hamiltonian.

        This method starts from the previously constructed Second-Born
        effective Hamiltonian stored in `self.HeffSBmat` and adds the
        full three-particle self-energy matrix to the three-particle block.

        The three-particle self-energy matrix is constructed using the
        six-index tensor `self.sigma3`. Its elements are evaluated between
        pairs of three-particle configurations stored in `self.nspace`.

        For two three-particle configurations $(a,b,c)$ and $(x,y,z)$,
        the corresponding matrix element is given by

        \[
        \Sigma_{abc,xyz}
        =
        \\text{self.sigma3}[a,b,c,x,y,z].
        \]

        The resulting effective Hamiltonian is assembled in block form,

        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & \Sigma_{1p,3p} \\\\
        \Sigma_{1p,3p}^{\dagger} &
        H_{3p}^{\mathrm{HF}}+\Sigma_{3p,3p}
        \\end{pmatrix}
        \]

        where $H_{1p}$ contains the one-particle Hartree-Fock energies,
        $\Sigma_{1p,3p}$ contains the one-particle/three-particle coupling,
        $H_{3p}^{\mathrm{HF}}$ contains the three-particle Hartree-Fock
        energies, and $\Sigma_{3p,3p}$ contains the full three-particle
        self-energy contribution.

        The three-particle self-energy is added to the corresponding
        lower-right block of a copy of `self.HeffSBmat`. The original
        Second-Born effective Hamiltonian remains unchanged.

        Parameters:
            None

        Returns:
            None

        Notes:
            The method requires the Second-Born effective Hamiltonian
            to be initialized in `self.HeffSBmat` and the three-particle
            self-energy tensor to be initialized in `self.sigma3`.

            A ValueError is raised if either required attribute is not
            initialized.

            The size of the resulting Hamiltonian is

            \[
            N_{\mathrm{eff}}
            =
            2N_{\mathrm{Bas}}
            + N_{\mathrm{3p}},
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial molecular
            orbitals and $N_{\mathrm{3p}}$ is the number of three-particle
            configurations stored in `self.nspace`.

            The resulting Hamiltonian is stored in the internal attribute
            `self.HeffMCDEmat`.

            Matrix elements with absolute values larger than $10^{-15}$
            are printed when `self.verbose >= 4`.
        
        See Also:
            -createSecondBornEffectiveHam :
            Constructs the initial Second-Born effective Hamiltonian.

            -HeffSecondBorn :
            Prints the nonzero matrix elements of the Second-Born
            effective Hamiltonian.

            -OldHeff :
            Older implementation of the full effective Hamiltonian,
            including diagonalization.
        """
        if self.HeffSBmat is None:
            raise ValueError("The second Born effective Hamiltonian has not been initialised with createSecondBornEffectiveHam")
        if self.sigma3 is None:
            raise ValueError("3-particle self energy not initialized with sigma3s")
        
        index=self.nBas*2
        self.HeffMCDEmat=self.HeffSBmat.copy()
        sigmaBody=np.zeros((len(self.nspace),len(self.nspace)))
        for index,element in enumerate(self.nspace):
            a=element[0]
            b=element[1]
            c=element[2]
            for index2,element2 in enumerate(self.nspace):
                x=element2[0]
                y=element2[1]
                z=element2[2]
                sigmaBody[index,index2]=self.sigma3[a,b,c,x,y,z]
        # print("Target shape:", self.HeffMCDEmat[index:index+sigmaBody.shape[0],
        #                                 index:index+sigmaBody.shape[1]].shape)
        # print("sigmaBody shape:", sigmaBody.shape)
        index=self.nBas*2
        self.HeffMCDEmat[index:index+sigmaBody.shape[0], index:index+sigmaBody.shape[1]]+=sigmaBody
        
        self.verbose4("Nonzero values of effective Hamiltionian")
        if self.verbose>=4:
            for ii in range(len(self.HeffMCDEmat)):
                for jj in range(len(self.HeffMCDEmat)):
                    if (abs(self.HeffMCDEmat[ii,jj])>1e-15):
                        self.verbose4('%4d %4d      %.5f'%(ii,jj,self.HeffMCDEmat[ii,jj]))
        
    
    def HeffSecondBorn(self):
        """
        Print the nonzero matrix elements of the Second-Born effective
        Hamiltonian.

        This method provides a diagnostic output of the previously
        constructed Second-Born effective Hamiltonian stored in
        `self.heffSBmat`.

        The method iterates over all matrix elements of the effective
        Hamiltonian and prints those whose absolute values exceed
        $10^{-15}$.

        The output includes the row index, column index, and corresponding
        matrix element, allowing the structure of the effective
        Hamiltonian to be inspected.

        Parameters:
            None

        Returns:
            None

        Notes:
            The method requires the Second-Born effective Hamiltonian
            to be initialized in `self.HeffSBmat`.

            A ValueError is raised if `self.HeffSBmat` is None.

            The diagnostic output is only generated when
            `self.verbose >= 4`.

            This method does not construct, modify, or diagonalize
            the effective Hamiltonian.

        See Also:
            -createSecondBornEffectiveHam :
            Constructs the Second-Born effective Hamiltonian.

            -HeffMCDE :
            Constructs the full MCDE effective Hamiltonian by adding
            the three-particle self-energy contribution.
        """
        if self.HeffSBmat is None:
            raise ValueError("The second Born effective Hamiltonian has not been initialised with createSecondBornEffectiveHam")

        
        
        
        self.verbose4("Nonzero values of effective Hamiltionian")
        if self.verbose>=4:
            for ii in range(len(self.heffSBmat)):
                for jj in range(len(self.heffSBmat)):
                    if (abs(self.heffSBmat[ii,jj])>1e-15):
                        self.verbose4('%4d %4d      %.5f'%(ii,jj,self.heffSBmat[ii,jj]))
    
    def OldHeffSB(self):
        """
        Construct and diagonalize the Second-Born effective Hamiltonian
        using the original implementation.

        This method constructs the Second-Born effective Hamiltonian from
        the Hartree-Fock molecular orbital energies and the three-particle
        coupling elements stored in `self.sigma3s`.

        The one-particle energies are generated by duplicating the molecular
        orbital energies for the two spin-orbital states associated with
        each spatial orbital. The three-particle Hartree-Fock energies
        are calculated according to

        \[
        E_{abc} = \epsilon_a + \epsilon_b - \epsilon_c,
        \]

        where $\epsilon_a$, $\epsilon_b$, and $\epsilon_c$ are the
        molecular orbital energies associated with the three-particle
        configuration.

        The effective Hamiltonian is assembled in block form,

        \[
        H_{\mathrm{SB}}
        =
        \\begin{pmatrix}
        H_{1p} & \\Sigma_{1p,3p} \\\\
        \\Sigma_{1p,3p}^{\dagger} & H_{3p}
        \\end{pmatrix}
        \]

        where $H_{1p}$ contains the one-particle Hartree-Fock energies,
        $H_{3p}$ contains the three-particle Hartree-Fock energies, and
        $\Sigma_{1p,3p}$ contains the coupling between the one- and
        three-particle sectors.

        The coupling matrix is constructed from the three-particle self-energy
        elements stored in `self.sigma3s`. The three-particle block contains
        only the diagonal Hartree-Fock energies.

        After constructing the effective Hamiltonian, the matrix is stored
        internally in `self.heffZ` and `self.HeffSBmat`. The eigenvalues
        and eigenvectors are subsequently calculated using
        `self.AuxillaryFunctions.eig`.

        Parameters:
            None

        Returns:
            evals:
                Eigenvalues of the Second-Born effective Hamiltonian.
                (numpy.ndarray)

            evecs:
                Eigenvectors of the Second-Born effective Hamiltonian.
                (numpy.ndarray)

        Notes:
            The size of the resulting Hamiltonian is

            \[
            N_{\mathrm{eff}}
            =
            2N_{\mathrm{Bas}}
            + N_{\mathrm{3p}},
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial molecular
            orbitals and $N_{\mathrm{3p}}$ is the number of three-particle
            configurations stored in `self.nspace`.

            The eigenvalues and eigenvectors are calculated from the
            complete dense effective Hamiltonian.

            The eigenvalues and corresponding eigenvectors are sorted
            internally for diagnostic output in ascending eigenvalue order.
            The original ordering of `evals` and `evecs` is retained in
            the returned values.

            The method updates the internal attributes
            `self.e01energies`, `self.e03energies`, `self.heffZ`,
            and `self.HeffSBmat`.

            Matrix elements with absolute values larger than $10^{-15}$
            are printed when `self.verbose >= 4`.

        See Also:
            -createSecondBornEffectiveHam :
            Constructs the Second-Born effective Hamiltonian without
            diagonalization.

            -HeffMCDE :
            Adds the full three-particle self-energy contribution to
            the Second-Born effective Hamiltonian.

            -OldHeff :
            Original implementation of the full effective Hamiltonian,
            including the complete three-particle self-energy.
        """
        self.verbose4("H effective")
        e01energies=np.zeros((self.nBas*2))
        self.verbose4("writing the double basis hf energies")
        for idx in range(self.nBas*2):
            jdx=int((idx)/2)
            e01energies[idx]=self.mo_en[jdx]
            self.verbose4('%4d   %.5f'%(jdx,self.mo_en[jdx]))
        
        self.verbose4("writing the triple particle hf energies")
        e03energies=[]
        sigmaShoulder=np.zeros((self.nBas*2,len(self.nspace)))
        sigmaBody=np.zeros((len(self.nspace),len(self.nspace)))
        for index,element in enumerate(self.nspace):
            a=element[0]
            b=element[1]
            c=element[2]
            
            e03energies.append(e01energies[a]+e01energies[b]-e01energies[c])
            self.verbose4('%4d %4d %4d   %.5f'%(a,b,c,e03energies[index]))
            
            
            for jdx in range(self.nBas*2):
                sigmaShoulder[jdx,index]=self.sigma3s[jdx,a,b,c]
            
        
            
        
        h03=np.diag(np.concatenate((e01energies,e03energies)))
        
            
        
        selfie=np.block([
            [np.zeros((self.nBas*2,self.nBas*2)),sigmaShoulder],
            [sigmaShoulder.T,sigmaBody]
            ])
        
        self.heffZ=np.add(h03,selfie)
        self.verbose4("Nonzero values of effective Hamiltionian")
        if self.verbose>=4:
            for ii in range(len(self.heffZ)):
                for jj in range(len(self.heffZ)):
                    if (abs(self.heffZ[ii,jj])>1e-15):
                        self.verbose4('%4d %4d      %.5f'%(ii,jj,self.heffZ[ii,jj]))
        
        self.HeffSBmat=np.add(h03,selfie)
        evals,evecs=self.AuxillaryFunctions.eig(np.add(h03,selfie))
        

        self.verbose4("Eigenvalues for H effective")
        if self.verbose>=4:
            idx = np.argsort(evals)  # use -eigvals for descending
            eigvals_sorted = evals[idx]
            eigvecs_sorted = evecs[:, idx]
            for ii in range(len(evals)):
                self.verbose4('%4d      %.5f'%(ii,eigvals_sorted[ii]))
        
        return evals,evecs

    def OldHeff(self):
        """
        Construct and diagonalize the full MCDE effective Hamiltonian
        using the original implementation.

        This method constructs the effective Hamiltonian from the
        Hartree-Fock molecular orbital energies, the one-particle/
        three-particle coupling elements stored in `self.sigma3s`,
        and the full three-particle self-energy tensor stored in
        `self.sigma3`.

        The one-particle energies are generated by duplicating the molecular
        orbital energies for the two spin-orbital states associated with
        each spatial orbital. The three-particle Hartree-Fock energies
        are calculated according to

        \[
        E_{abc} = \epsilon_a + \epsilon_b - \epsilon_c,
        \]

        where $\epsilon_a$, $\epsilon_b$, and $\epsilon_c$ are the
        molecular orbital energies associated with the three-particle
        configuration.

        The effective Hamiltonian is assembled in block form,

        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & \\Sigma_{1p,3p} \\\\
        \\Sigma_{1p,3p}^{\dagger} &
        H_{3p}^{\mathrm{HF}}+\\Sigma_{3p,3p}
        \\end{pmatrix}
        \]

        where $H_{1p}$ contains the one-particle Hartree-Fock energies,
        $H_{3p}^{\mathrm{HF}}$ contains the three-particle Hartree-Fock
        energies, $\Sigma_{1p,3p}$ contains the coupling between the
        one- and three-particle sectors, and $\Sigma_{3p,3p}$ contains
        the full three-particle self-energy contribution.

        The coupling between the one- and three-particle sectors is
        constructed using `self.sigma3s`. The three-particle self-energy
        matrix is constructed by evaluating `self.sigma3` between all
        pairs of three-particle configurations stored in `self.nspace`.

        After assembling the effective Hamiltonian, the method calculates
        its eigenvalues and eigenvectors using
        `self.AuxillaryFunctions.eig`.

        Parameters:
            None

        Returns:
            evals:
                Eigenvalues of the full MCDE effective Hamiltonian.
                (numpy.ndarray)

            evecs:
                Eigenvectors of the full MCDE effective Hamiltonian.
                (numpy.ndarray)

            sigmaShoulder:
                Coupling matrix between the one-particle and
                three-particle sectors, constructed from `self.sigma3s`.
                (numpy.ndarray)

            sigmaBody:
                Full three-particle self-energy matrix constructed
                from `self.sigma3`.
                (numpy.ndarray)

        Notes:
            The size of the resulting Hamiltonian is

            \[
            N_{\mathrm{eff}}
            =
            2N_{\mathrm{Bas}}
            + N_{\mathrm{3p}},
            \]

            where $N_{\mathrm{Bas}}$ is the number of spatial molecular
            orbitals and $N_{\mathrm{3p}}$ is the number of three-particle
            configurations stored in `self.nspace`.

            The full three-particle self-energy matrix is explicitly
            constructed by iterating over all pairs of three-particle
            configurations.

            The method stores the constructed Hamiltonian in
            `self.heffZ`.

            The eigenvalues and eigenvectors are calculated from the
            complete dense effective Hamiltonian.

            Matrix elements with absolute values larger than $10^{-15}$
            are printed when `self.verbose >= 4`.

        See Also:
            -OldHeffSB :
            Original Second-Born effective Hamiltonian construction,
            without the full three-particle self-energy contribution.

            -createSecondBornEffectiveHam :
            Constructs the initial Second-Born effective Hamiltonian.

            -HeffMCDE :
            Alternative implementation that adds the full three-particle
            self-energy to an existing Second-Born effective Hamiltonian.
        """
        self.verbose4("H effective")
        e01energies=np.zeros((self.nBas*2))
        self.verbose4("writing the double basis hf energies")
        for idx in range(self.nBas*2):
            jdx=int((idx)/2)
            e01energies[idx]=self.mo_en[jdx]
            self.verbose4('%4d   %.5f'%(jdx,self.mo_en[jdx]))
        
        self.verbose4("writing the triple particle hf energies")
        e03energies=[]
        sigmaShoulder=np.zeros((self.nBas*2,len(self.nspace)))
        sigmaBody=np.zeros((len(self.nspace),len(self.nspace)))
        for index,element in enumerate(self.nspace):
            a=element[0]
            b=element[1]
            c=element[2]
            
            e03energies.append(e01energies[a]+e01energies[b]-e01energies[c])
            self.verbose4('%4d %4d %4d   %.5f'%(a,b,c,e03energies[index]))
            
            
            for jdx in range(self.nBas*2):
                sigmaShoulder[jdx,index]=self.sigma3s[jdx,a,b,c]
            
            for index2,element2 in enumerate(self.nspace):
                x=element2[0]
                y=element2[1]
                z=element2[2]
                sigmaBody[index,index2]=self.sigma3[a,b,c,x,y,z]
            
        
        h03=np.diag(np.concatenate((e01energies,e03energies)))
        
            
        
        selfie=np.block([
            [np.zeros((self.nBas*2,self.nBas*2)),sigmaShoulder],
            [sigmaShoulder.T,sigmaBody]
            ])
        
        self.heffZ=np.add(h03,selfie)
        self.verbose4("Nonzero values of effective Hamiltionian")
        if self.verbose>=4:
            for ii in range(len(self.heffZ)):
                for jj in range(len(self.heffZ)):
                    if (abs(self.heffZ[ii,jj])>1e-15):
                        self.verbose4('%4d %4d      %.5f'%(ii,jj,self.heffZ[ii,jj]))
        
        evals,evecs=self.AuxillaryFunctions.eig(np.add(h03,selfie))
        idx = np.argsort(evals)  # use -eigvals for descending
       # eigvals_sorted = evals[idx]
       # eigvecs_sorted = evecs[:, idx]

        self.verbose4("Eigenvalues for H effective")
        if self.verbose>=4:
            for ii in range(len(evals)):
                self.verbose4('%4d      %.5f'%(ii,evals[ii]))
        
        return evals,evecs,sigmaShoulder,sigmaBody

#%% spin adapted effective Hamiltonian

    # def createSecondBornEffectiveSpinAdaptedHam(self):
        
    #     self.verbose3("create Second Born Effective Spin Adapted Hamiltonian")
        
        
    #     def d(a,b):
    #         return 1 if a==b else 0
        
        
    #     #transform spinorbitals to spatial orbitals
    #     nspace_spatials0=[]
    #     for entry in self.nspace:
    #         nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
    #     #remove duplicates
    #     seen = set()
    #     nspace_spatials = []
    #     for item in nspace_spatials0:
    #         t = tuple(item)
    #         if t not in seen:
    #             seen.add(t)
    #             nspace_spatials.append(item)
        
    #     self.verbose3("Length of 3-particle basis: " + str(len(nspace_spatials)))
    #     self.verbose4(nspace_spatials)
    #     ray=[]
    #     for i in range(self.nBas):
    #         ray.append(self.mo_en[i])
    #     head=np.diag(ray)
        
    #     #create wing
        
    #     wing=np.zeros((len(nspace_spatials)*2,len(ray)))
        
    #     for leftindex,left in enumerate(nspace_spatials):
    #         [i,j,l]=left
    #         for rightindex,m in enumerate(np.arange(self.nBas)):
    #             C3=np.sqrt(.5)**(d(i,j))*np.sqrt(.5)*(self.sigma_mo_gabi(i,j,l,m)+self.sigma_mo_gabi(i,j,m,l))
    #             C4=np.sqrt(3/2)*(self.sigma_mo_gabi(i,j,l,m)-self.sigma_mo_gabi(i,j,m,l))
                
    #             wing[2*leftindex,rightindex]=C3
    #             wing[2*leftindex+1,rightindex]=C4
        
    #     #create body matrix
        
    #     body=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
    #     # bodyHF=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
    #     for leftindex,left in enumerate(nspace_spatials):
    #         [i,j,l]=left
            
    #         for rightindex,right in enumerate(nspace_spatials):
    #             [m,o,k]=right
                
                
    #             A1=np.sqrt(.5)**(d(m,o))*np.sqrt(.5)**(d(i,j))*(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)+self.sigma_mo_gabi(i,j,m,o))
    #                                                           +d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-.5*self.sigma_mo_gabi(i,k,o,l))
    #                                                           +d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-.5*self.sigma_mo_gabi(j,k,m,l))
    #                                                           +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-.5*self.sigma_mo_gabi(i,k,m,l))
    #                                                           +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-.5*self.sigma_mo_gabi(j,k,o,l)))
    #             A2=(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)-self.sigma_mo_gabi(i,j,m,o))
    #                                                           -d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-1.5*self.sigma_mo_gabi(i,k,o,l))
    #                                                           -d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-1.5*self.sigma_mo_gabi(j,k,m,l))
    #                                                           +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-1.5*self.sigma_mo_gabi(i,k,m,l))
    #                                                           +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-1.5*self.sigma_mo_gabi(j,k,o,l)))
    #             F1=np.sqrt(.5)**(d(i,j))*(np.sqrt(3)/2)*(-d(m,j)*self.sigma_mo_gabi(i,k,o,l)+d(i,o)*self.sigma_mo_gabi(j,k,m,l)
    #                                                   +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
    #                                                   -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
    #             F2=np.sqrt(.5)**(d(m,o))*(np.sqrt(3)/2)*(d(m,j)*self.sigma_mo_gabi(i,k,o,l)-d(i,o)*self.sigma_mo_gabi(j,k,m,l)
    #                                                   +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
    #                                                   -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
                
                
    #             fi = 0 if (i >= self.nO) else 1
    #             fj = 0 if (j >= self.nO) else 1
    #             fl = 0 if (l >= self.nO) else 1
    #             prefac=-((1-fi)*(1-fj)*fl-fi*fj*(1-fl))
                
    #             ei=self.mo_en[i]
    #             ej=self.mo_en[j]
    #             el=self.mo_en[l]
    #             de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                
                
    #             body[2*leftindex,2*rightindex]=de+prefac*A1
    #             body[2*leftindex,2*rightindex+1]=prefac*F1
    #             body[2*leftindex+1,2*rightindex]=prefac*F2
    #             body[2*leftindex+1,2*rightindex+1]=de+prefac*A2
                
    #     H3upd=np.block([[head,np.transpose(wing)],[wing,body]])
        
    #     return H3upd
    
    # def HeffSBSpinAdapt(self):
    #     if self.HeffSBSpinAdaptMat is None:
    #         raise ValueError("the effective Hamiltonian spin adapted matrix is not initialized with createSecondBornEffectiveSpinAdaptedHam")
    #     self.HeffSBSpinAdaptMat=np.where(np.abs(self.HeffSBSpinAdaptMat) < self.zero_tol, 0.0, self.HeffSBSpinAdaptMat)
    #     self.HeffSBSpinAdaptMat=self.AuxillaryFunctions.remove_isolated_diagonals(self.HeffSBSpinAdaptMat)
        
    # def HeffMCDESpinAdapt(self):
    #     if self.HeffSBSpinAdaptMat is None:
    #         raise ValueError("the effective Hamiltonian spin adapted matrix is not initialized with createSecondBornEffectiveSpinAdaptedHam")
    #     self.HeffMCDESpinAdapt=self.HeffSBSpinAdapt.copy()
        
        
        
    #     self.HeffMCDESpinAdaptMat=np.where(np.abs(self.HeffMCDESpinAdaptMat) < self.zero_tol, 0.0, self.HeffMCDESpinAdaptMat)
    #     self.HeffMCDESpinAdaptMat=self.AuxillaryFunctions.remove_isolated_diagonals(self.HeffMCDESpinAdaptMat)



    def spinAdaptedMCDE(self,secondBorn=False):
        """
        OUTDATED:
        Construct the spin-adapted dense MCDE effective Hamiltonian, without using broadcasting.
        It is not very efficient. Use `spinAdaptedMCDESparse` instead.
        
        This method transforms the spin-orbital three-particle basis into a
        spin-adapted spatial-orbital basis and constructs the corresponding
        MCDE effective Hamiltonian in dense matrix format. The resulting matrix
        contains the one-particle sector, the spin-adapted three-particle sector,
        and the coupling between them.
        
        The spin-adapted basis is generated by collapsing spin-orbital indices
        onto spatial-orbital indices and removing duplicate configurations.
        For each spatial configuration, singlet-coupled and triplet-coupled
        three-particle states are constructed, yielding two spin-adapted states
        per spatial basis function.
        
        The effective Hamiltonian is assembled in block form,
        
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & V^\dagger \\\\
        V & H_{3p}
        \\end{pmatrix}
        \]
        
        where $H_{1p}$ is the one-particle block, $H_{3p}$ is the
        spin-adapted three-particle block, and $V$ contains the coupling
        between the one- and three-particle sectors.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian  (numpy array)
            matrix (optional):
                Spin-adapted second Born MCDE effective Hamiltonian  (numpy array)
        
        Notes:
            The size of the resulting Hamiltonian is
            
            \[
            N_{\mathrm{eff}}
            =
            N_{\mathrm{1p}}
            + 2 N_{\mathrm{3p}},
            \]
            
            where $N_{\mathrm{1p}}$ is the number of one-particle basis
            functions and $N_{\mathrm{3p}}$ is the number of unique spatial
            three-particle configurations.
            
            The factor of two arises from the two spin-adapted coupling channels
            associated with each spatial three-particle configuration.
        
            The method updates the internal attribute
            `self.nspace_spatials_MCDE` to reflect the reduced spin-adapted basis
            after any pruning operations.
        
        See Also:
            -spinAdaptedMCDESparse :
            Very fast, but memory expensive dense spin-adapted MCDE implementation.
        
            -spinAdaptedMCDESparseChunks :
            A speed and memory balanced implementation of the dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDEwithWSparse :
            like spinAdaptedMCDESparseOrig, but with the exchange V switched with W.

            -spinAdaptedMCDESparseOrig :
            Slow sparse spin-adapted MCDE Hamiltonian construction.
        """
        self.status()
        self.verbose3("Spin transformed MCDE")
        self.verbose3("Second Born? "+str(secondBorn))
        
        def d(a,b):
            return 1 if a==b else 0
        
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        #initialize 1part+3part nspace index
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))
        
        self.verbose3("Length of 3-particle basis: " + str(len(nspace_spatials)))
        self.verbose4(nspace_spatials)
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=np.diag(ray)
        
        #create wing
        
        wing=np.zeros((len(nspace_spatials)*2,len(ray)))
        
        for leftindex,left in enumerate(nspace_spatials):
            [i,j,l]=left
            for rightindex,m in enumerate(np.arange(self.nBas)):
                C3=np.sqrt(.5)**(d(i,j))*np.sqrt(.5)*(self.sigma_mo_gabi(i,j,l,m)+self.sigma_mo_gabi(i,j,m,l))
                C4=np.sqrt(3/2)*(self.sigma_mo_gabi(i,j,l,m)-self.sigma_mo_gabi(i,j,m,l))
                
                wing[2*leftindex,rightindex]=C3
                wing[2*leftindex+1,rightindex]=C4
        
        #create body matrix
        
        body=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
        # bodyHF=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
        for leftindex,left in enumerate(nspace_spatials):
            [i,j,l]=left
            
            for rightindex,right in enumerate(nspace_spatials):
                [m,o,k]=right
                
                
                A1=np.sqrt(.5)**(d(m,o))*np.sqrt(.5)**(d(i,j))*(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)+self.sigma_mo_gabi(i,j,m,o))
                                                              +d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-.5*self.sigma_mo_gabi(i,k,o,l))
                                                              +d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-.5*self.sigma_mo_gabi(j,k,m,l))
                                                              +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-.5*self.sigma_mo_gabi(i,k,m,l))
                                                              +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-.5*self.sigma_mo_gabi(j,k,o,l)))
                A2=(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)-self.sigma_mo_gabi(i,j,m,o))
                                                              -d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-1.5*self.sigma_mo_gabi(i,k,o,l))
                                                              -d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-1.5*self.sigma_mo_gabi(j,k,m,l))
                                                              +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-1.5*self.sigma_mo_gabi(i,k,m,l))
                                                              +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-1.5*self.sigma_mo_gabi(j,k,o,l)))
                F1=np.sqrt(.5)**(d(i,j))*(np.sqrt(3)/2)*(-d(m,j)*self.sigma_mo_gabi(i,k,o,l)+d(i,o)*self.sigma_mo_gabi(j,k,m,l)
                                                      +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
                                                      -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
                F2=np.sqrt(.5)**(d(m,o))*(np.sqrt(3)/2)*(d(m,j)*self.sigma_mo_gabi(i,k,o,l)-d(i,o)*self.sigma_mo_gabi(j,k,m,l)
                                                      +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
                                                      -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
                
                
                fi = 0 if (i >= self.nO) else 1
                fj = 0 if (j >= self.nO) else 1
                fl = 0 if (l >= self.nO) else 1
                prefac=-((1-fi)*(1-fj)*fl-fi*fj*(1-fl))
                
                ei=self.mo_en[i]
                ej=self.mo_en[j]
                el=self.mo_en[l]
                de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                
                
                body[2*leftindex,2*rightindex]=de+prefac*A1
                body[2*leftindex,2*rightindex+1]=prefac*F1
                body[2*leftindex+1,2*rightindex]=prefac*F2
                body[2*leftindex+1,2*rightindex+1]=de+prefac*A2
                
                # bodyHF[2*leftindex,2*rightindex]=de
                # bodyHF[2*leftindex+1,2*rightindex+1]=de
        
        if secondBorn:
            bodySB=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            
            for leftindex,left in enumerate(nspace_spatials):
                [i,j,l]=left
                
                for rightindex,right in enumerate(nspace_spatials):
                    [m,o,k]=right
                    
                    
                    ei=self.mo_en[i]
                    ej=self.mo_en[j]
                    el=self.mo_en[l]
                    de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                    
                    
                    bodySB[2*leftindex,2*rightindex]=de
                    bodySB[2*leftindex,2*rightindex+1]=0
                    bodySB[2*leftindex+1,2*rightindex]=0
                    bodySB[2*leftindex+1,2*rightindex+1]=de
        
        H3upd=np.block([[head,np.transpose(wing)],[wing,body]])
        
        
        
        H3upd=np.where(np.abs(H3upd) < self.zero_tol, 0.0, H3upd)
        
        if secondBorn:
            H3SB=np.block([[head,np.transpose(wing)],[wing,bodySB]])
            H3SB=np.where(np.abs(H3SB) < self.zero_tol, 0.0, H3SB)
            H3SB,self.nspace_spatials_SB=self.AuxillaryFunctions.remove_isolated_diagonals(H3SB,spaceObj,self.remove_single_values)
        
        
        H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals(H3upd,spaceObj,self.remove_single_values)
        
        
        
        self.timed("Creating spin Opt eff. Hamiltonian",2)
        
        if secondBorn:
            return H3upd,H3SB
        return H3upd

    #Doesn't really work# 
    # def spinAdaptedMCDEFullChunks(self,secondBorn=False):
    #     self.verbose3("Full MCDE Chunks")
    #     self.verbose3("Second Born? "+str(secondBorn))
        
    #     datatype=self.data_type_sparse
    #     NBAS=2*self.nBas
    #     NO=2*self.nO
    #     #  small number
    #     def sqrt(x):
    #         return np.sqrt(x).astype(datatype)
        
    #     def check32(arr):
    #         prod=np.prod(arr.shape)
    #         res=(prod*4==arr.nbytes)
    #         if res:
    #             print("Is 32")
    #         else:
    #             print("Is not 32, its ",type(arr))
    #             print("Size: ",arr.nbytes)
    #             print("Theory: ", prod*4)
    #             sys.exit()
                
    #     def check16(arr):
    #         return None
    #         prod=np.prod(arr.shape)
    #         res=(prod*2==arr.nbytes)
    #         if res:
    #             print("Is 16")
    #         else:
    #             print("Is not 16, its ",type(arr))
    #             print("Size: ",arr.nbytes)
    #             print("Theory: ", prod*2)
    #             sys.exit()
        

        
    #     nspace3particle = np.array(self.nspace)   # shape (N,3)
    #     spaceObj=MCDE.Nspace(np.arange(NBAS),self.nspace)

    #     # head
    #     ray=[]
    #     for i in range(NBAS):
    #         ray.append(self.mo_en[i//2])
    #     head=np.diag(ray).astype(datatype)
        
    #     # check32(head)

    #     nBasspace=np.arange(NBAS)
    #     mwing = nBasspace[:,None]
        
    #     N = len(nspace3particle)
        
    #     chunk_size = max(N//100,2)
    #     chunk_size = 5000 if chunk_size > 5000 else chunk_size
    #     chunk_size = 1
    #     nchunks = [
    #         (i, i + len(nspace3particle[i:i+chunk_size]), nspace3particle[i:i+chunk_size])
    #         for i in range(0, len(nspace3particle), chunk_size)
    #     ]
        
        
        
    #     def speedUpCore(nspaceL,nspaceR):
            
    #         body_out = None
            
    #         i = nspaceL[:, 0]
    #         j = nspaceL[:, 1]
    #         l = nspaceL[:, 2]
            
    #         m = nspaceR[:, 0]
    #         o = nspaceR[:, 1]
    #         k = nspaceR[:, 2]
            
    #         iL = i[:, None]
    #         jL = j[:, None]
    #         lL = l[:, None]
            
    #         mR = m[None, :]
    #         oR = o[None, :]
    #         kR = k[None, :]
            
    #         dim = (iL == mR).astype(datatype)
    #         djo = (jL == oR).astype(datatype)
    #         dlk = (lL == kR).astype(datatype)
            
    #         dmj = (mR == jL).astype(datatype)
    #         dio = (iL == oR).astype(datatype)
    #         doj = (oR == jL).astype(datatype)
            
    #         ei = self.mo_en[i//2].astype(datatype)
    #         ej = self.mo_en[j//2].astype(datatype)
    #         el = self.mo_en[l//2].astype(datatype)
            
    #         eiL = ei[:, None]
    #         ejL = ej[:, None]
    #         elL = el[:, None]
            
    #         # check16(dlk)
            
    #         de = ((eiL - (elL - ejL)) * dim * djo * dlk).astype(datatype)
          
    #         # check32(de)
    #         #memory expensive!
            
    #         sigma=self.eri_mo_gabi.astype(datatype)
            
            
    #         # S_ijom = (iL%2 == mR%2 or jL%2 == oR%2)*sigma[iL, jL, oR, mR].astype(datatype)
    #         # S_ijmo = (iL%2 == oR%2 or jL%2 == mR%2)*sigma[iL, jL, mR, oR].astype(datatype)
    #         # S_iklo = (iL%2 == oR%2 or lL%2 == kR%2)*sigma[iL, kR, lL, oR].astype(datatype)
    #         # S_ikol = (iL%2 == lL%2 or oR%2 == kR%2)*sigma[iL, kR, oR, lL].astype(datatype)
    #         # S_jklm = (jL%2 == mR%2 or lL%2 == kR%2)*sigma[jL, kR, lL, mR].astype(datatype)
    #         # S_jkml = (jL%2 == lL%2 or mR%2 == kR%2)*sigma[jL, kR, mR, lL].astype(datatype)
    #         # S_iklm = (iL%2 == mR%2 or lL%2 == kR%2)*sigma[iL, kR, lL, mR].astype(datatype)
    #         # S_ikml = (iL%2 == lL%2 or mR%2 == kR%2)*sigma[iL, kR, mR, lL].astype(datatype)
    #         # S_jklo = (jL%2 == oR%2 or kR%2 == lL%2)*sigma[jL, kR, lL, oR].astype(datatype)
    #         # S_jkol = (jL%2 == lL%2 or kR%2 == oR%2)*sigma[jL, kR, oR, lL].astype(datatype)
            
    #         dividefactor=2
    #         S_1 = (((iL%2 + mR%2 + jL%2 + oR%2)%2==0)     
    #                *(((iL % 2 == mR % 2) | (jL % 2 == oR % 2))
    #                                                *sigma[iL//dividefactor, jL//dividefactor, oR//dividefactor, mR//dividefactor]-
    #                                                ((iL % 2 == oR % 2) | (jL % 2 == mR % 2))*sigma[iL//dividefactor, jL//dividefactor, mR//dividefactor, oR//dividefactor])).astype(datatype)
    #         S_2 = (((iL%2 + kR%2 + lL%2 + oR%2)%2==0)
    #                *(((iL % 2 == oR % 2) | (lL % 2 == kR % 2))*sigma[iL//dividefactor, kR//dividefactor, lL//dividefactor, oR//dividefactor]-
    #                                                ((iL % 2 == kR % 2) | (lL % 2 == oR % 2))*sigma[iL//2, kR//dividefactor, oR//dividefactor, lL//dividefactor])).astype(datatype)
    #         S_3 = (((jL%2 + kR%2 + lL%2 + mR%2)%2==0)
    #                *(((jL % 2 == mR % 2) | (lL % 2 == kR % 2))*sigma[jL//dividefactor, kR//dividefactor, lL//dividefactor, mR//dividefactor]-
    #                                                ((jL % 2 == lL % 2) | (mR % 2 == kR % 2))*sigma[jL//dividefactor, kR//dividefactor, mR//dividefactor, lL//dividefactor])).astype(datatype)
    #         S_4 = (((iL%2 + kR%2 + lL%2 + mR%2)%2==0)
    #                *(((iL % 2 == mR % 2) | (lL % 2 == kR % 2))*sigma[iL//dividefactor, kR//dividefactor, lL//dividefactor, mR//dividefactor]-
    #                                                ((iL % 2 == lL % 2) | (mR % 2 == kR % 2))*sigma[iL//dividefactor, kR//dividefactor, mR//dividefactor, lL//dividefactor])).astype(datatype)
    #         S_5 = (((jL%2 + kR%2 + lL%2 + oR%2)%2==0)
    #                *(((jL % 2 == oR % 2) | (lL % 2 == kR % 2))*sigma[jL//dividefactor, kR//dividefactor, lL//dividefactor, oR//dividefactor]-
    #                                                ((jL % 2 == lL % 2) | (kR % 2 == oR % 2))*sigma[jL//dividefactor, kR//dividefactor, oR//dividefactor, lL//dividefactor])).astype(datatype)
            
    #         # spinmatch_ijom = (iL%2 == mR%2 or jL%2 == oR%2).astype(datatype)
    #         # spinmatch_ijmo = (iL%2 == oR%2 or jL%2 == mR%2).astype(datatype)
    #         # spinmatch_iklo = (iL%2 == oR%2 or lL%2 == kR%2).astype(datatype)
    #         # spinmatch_ikol = (iL%2 == lL%2 or oR%2 == kR%2).astype(datatype)
    #         # spinmatch_jklm = (jL%2 == mR%2 or lL%2 == kR%2).astype(datatype)
    #         # spinmatch_jkml = (jL%2 == lL%2 or mR%2 == kR%2).astype(datatype)
    #         # spinmatch_iklm = (iL%2 == mR%2 or lL%2 == kR%2).astype(datatype)
    #         # spinmatch_ikml = (iL%2 == lL%2 or mR%2 == kR%2).astype(datatype)
    #         # spinmatch_jklo = (jL%2 == oR%2 or kR%2 == lL%2).astype(datatype)
    #         # spinmatch_jkol = (jL%2 == lL%2 or kR%2 == oR%2).astype(datatype)
            
    #         # spintotalmatch_ijom=((iL%2 + mR%2 + jL%2 + oR%2)%2==0).astype(datatype)
    #         # spintotalmatch_iklo=((iL%2 + kR%2 + lL%2 + oR%2)%2==0).astype(datatype)
    #         # spintotalmatch_jklm=((jL%2 + kR%2 + lL%2 + mR%2)%2==0).astype(datatype)
    #         # spintotalmatch_iklm=((iL%2 + kR%2 + lL%2 + mR%2)%2==0).astype(datatype)
    #         # spintotalmatch_jklo=((jL%2 + kR%2 + lL%2 + oR%2)%2==0).astype(datatype)
            
    #         djo = (jL == oR).astype(datatype)
    #         dlk = (lL == kR).astype(datatype)
            
    #         dmj = (mR == jL).astype(datatype)
    #         dio = (iL == oR).astype(datatype)
    #         doj = (oR == jL).astype(datatype)
            
    #         fi = (i < NO).astype(np.int32)
    #         fj = (j < NO).astype(np.int32)
    #         fl = (l < NO).astype(np.int32)
            
    #         fiL = fi[:, None]
    #         fjL = fj[:, None]
    #         flL = fl[:, None]
            
    #         prefac = (((1-fiL)*(1-fjL)*flL - fiL*fjL*(1-flL))).astype(datatype)
    #         # print(de)
    #         # print(prefac)
    #         # interaction = (de+prefac*(dlk*S_1+dmj*S_2+dio*S_3-doj*S_4-dim*S_5)).astype(datatype)
    #         body_out = (de+prefac*(dlk*S_1+dmj*S_2+dio*S_3-doj*S_4-dim*S_5)).astype(datatype)
            
    #         # print("the body")
    #         # print(body_out)
            
            
    #         # print("the interaction")
    #         # print(interaction)
    #         # print(interaction - interaction.T)
            
    #         # terms = {
    #         #     "dlk*S1": dlk*S_1,
    #         #     "dmj*S2": dmj*S_2,
    #         #     "dio*S3": dio*S_3,
    #         #     "doj*S4": doj*S_4,
    #         #     "dim*S5": dim*S_5,
    #         # }
            
    #         # for name, term in terms.items():
    #         #     print(name)
    #         #     print(term)
    #         #     print(term - term.T)
            
    #         # sys.exit()
    #         # body = de
    #         return body_out
        
    #     def speedUpShoulder(nspaceR):

    #         m = nspaceR[:, 0]
    #         o = nspaceR[:, 1]
    #         k = nspaceR[:, 2]
            
    #         mR = m[None, :]
    #         oR = o[None, :]
    #         kR = k[None, :]
                    
    #         sigma=self.eri_mo_gabi.astype(datatype)
         
    #         dividefactor=2

    #         cond1 = ((mwing % 2 + mR % 2 + kR % 2 + oR % 2) % 2 == 0).astype(datatype)
            
    #         term1 = ((mwing % 2 == mR % 2) | (kR % 2 == oR % 2)).astype(datatype)
            
    #         term2 = ((mwing % 2 == oR % 2) | (kR % 2 == mR % 2)).astype(datatype)
            
    #         s_1 = (
    #             cond1 *
    #             (
    #                 term1 * sigma[mwing // dividefactor,
    #                               kR // dividefactor,
    #                               oR // dividefactor,
    #                               mR // dividefactor]
    #                 -
    #                 term2 * sigma[mwing // dividefactor,
    #                               kR // dividefactor,
    #                               mR // dividefactor,
    #                               oR // dividefactor]
    #             )
    #         ).astype(datatype)
            
    #         return s_1
        
    #     body = np.zeros((N, N),dtype=datatype)
          
    #     wing = np.zeros((NBAS,len(nspace3particle)),dtype=datatype)
    #     # print(wing.shape)
    #     for tchunkR in nchunks:
    #         (indexR0, indexR1, chunkR) = tchunkR
    #         shoulderchunk=speedUpShoulder(chunkR)
    #         c0 = indexR0
    #         c1 = indexR1
    #         # print(c0)
    #         # print(c1)
    #         # print(shoulderchunk.shape)
    #         # print(wing[:NBAS,c0:c1].shape)
    #         # print(wing[:NBAS,c0:c1].shape)
    #         wing[:NBAS,c0:c1] = shoulderchunk
    #         for tchunkL in nchunks:
                
    #             (indexL0, indexL1, chunkL) = tchunkL
                
                
    #             # indexL0=indexL
    #             # indexL1=indexL+chunk_size
    #             # indexR0=indexR
    #             # indexR1=indexR+chunk_size
                
    #             bodychunk=speedUpCore(chunkL,chunkR)
    #             bodychunkB=speedUpCore(chunkR,chunkL).conj().T
    #             if not np.allclose(bodychunk,bodychunkB):
    #                 print(bodychunk)
    #                 print(bodychunkB)
    #                 print(chunkL)
    #                 print(chunkR)
    #                 print(indexL0)
    #                 print(indexR0)
    #                 sys.exit()
                
    #             r0 = indexL0
    #             r1 = indexL1
                
                
    #             # even-even (A)
    #             body[r0:r1, c0:c1] = bodychunk

    #     body[np.abs(body) < self.sparse_tol] = 0.0
    #     head[np.abs(head) < self.sparse_tol] = 0.0
    #     wing[np.abs(wing) < self.sparse_tol] = 0.0
    #     # body_sparse = csr_matrix(body)
    #     # print(wing.shape)
    #     # print(body.shape)
    #     # print(head.shape)
        
        
    #     H3upd=scipy.sparse.bmat([[head,wing],[np.transpose(wing),body]], format='csr', dtype=datatype)
        
    #     # check16(H3upd)
        
    #     H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
        
    #     self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        
        
    #     return H3upd

#%% Sparse
    
    @staticmethod
    def compute_body_block(args):
        """
        Construct the spin-adapted sparse MCDE effective Hamiltonian body terms for
        :meth:`spinAdaptedMCDESparseParallel`.
        
        Parameters:
            args : 
                list of parameters for the construction of a part of the body terms.
                (chunk, nspace_spatials, nBas, mo_en, nO, sparse_tol, sigma_func, datatype, sqrt)
                - chunk: list of indices of three-particle basis states used to determine the rows over which to calculate the body terms. All columns within these rows are calculated. (list(int))
                - nspace_spatials: list of three-particle basis states. (np.array)
                - nBas: number of one-particle states. (int)
                - mo_en: one-particle energies. (np.array)
                - nO: number of occupied one-particle states. (int)
                - sparse_tol: tolerance of sparsity. (np.float)
                - sigma_func: three-particle self-energy. (np.array)
                - datatype: np.float32 or np.float64, for the data stored in the matrix elements. (np.datatype)
                - sqrt: square root function supporting `datatype`. (function) 
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian chunk in sparse CSR format. (scipy.sparse.csr_matrix)
        
                
        See Also:
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -compute_wing_block :
            computes blocks of the spin-adapted sparse MCDE effective Hamiltonian coupling.
        """        
        (chunk, nspace_spatials, mo_en, nO, sparse_tol, sigma_func, datatype, sqrt) = args
    
        def check32(arr):
            prod=np.prod(arr.shape)
            res=(prod*4==arr.nbytes)
            if res:
                print("Is 32")
            else:
                print("Is not 32, its ",type(arr))
                print("Size: ",arr.nbytes)
                print("Theory: ", prod*4)
                sys.exit()
    
        d = lambda a,b: 1 if a==b else 0
    
        
        results = []
    
        
        
    
        prefacA1=datatype(0.5)
        prefacA2=datatype(1.5)
        sqrt2=sqrt(.5)
        sqrt3 = (sqrt(3.0) / 2.0).astype(datatype)
        
        
        for leftindex in chunk:
            i, j, l = nspace_spatials[leftindex]
            ei = mo_en[i]
            ej = mo_en[j]
            el = mo_en[l]
        
            fi = datatype(0) if (i >= nO) else datatype(1)
            fj = datatype(0) if (j >= nO) else datatype(1)
            fl = datatype(0) if (l >= nO) else datatype(1)
            prefac_base = datatype(-((1-fi)*(1-fj)*fl - fi*fj*(1-fl)))
            for rightindex, right in enumerate(nspace_spatials):
                m,o,k = right
        
                de = (ei - (el - ej)) * d(i,m)*d(j,o)*d(l,k)
        
                # A1
                
                s_ij=sqrt2**d(i,j)
                s_mo = sqrt2**d(m,o)
                
                A1 = s_mo * s_ij * (
                    -d(l,k) * (sigma_func[i,j,o,m] + sigma_func[i,j,m,o])
                    + d(m,j) * (sigma_func[i,k,l,o] - prefacA1 * sigma_func[i,k,o,l])
                    + d(i,o) * (sigma_func[j,k,l,m] - prefacA1 * sigma_func[j,k,m,l])
                    + d(o,j) * (sigma_func[i,k,l,m] - prefacA1 * sigma_func[i,k,m,l])
                    + d(i,m) * (sigma_func[j,k,l,o] - prefacA1 * sigma_func[j,k,o,l])
                )
                
                # A2
                A2 = (
                    -d(l,k)*(sigma_func[i,j,o,m]-sigma_func[i,j,m,o])
                    -d(m,j)*(sigma_func[i,k,l,o]-prefacA2*sigma_func[i,k,o,l])
                    -d(i,o)*(sigma_func[j,k,l,m]-prefacA2*sigma_func[j,k,m,l])
                    +d(o,j)*(sigma_func[i,k,l,m]-prefacA2*sigma_func[i,k,m,l])
                    +d(i,m)*(sigma_func[j,k,l,o]-prefacA2*sigma_func[i,k,o,l])
                )
        
                A2 = (
                    -d(l,k) * (sigma_func[i,j,o,m] - sigma_func[i,j,m,o])
                    - d(m,j) * (sigma_func[i,k,l,o] - prefacA2 * sigma_func[i,k,o,l])
                    - d(i,o) * (sigma_func[j,k,l,m] - prefacA2 * sigma_func[j,k,m,l])
                    + d(o,j) * (sigma_func[i,k,l,m] - prefacA2 * sigma_func[i,k,m,l])
                    + d(i,m) * (sigma_func[j,k,l,o] - prefacA2 * sigma_func[j,k,o,l])
                )
        
                F1 = np.sqrt(.5)**(d(i,j))*(np.sqrt(3)/2)*(
                    -d(m,j)*sigma_func[i,k,o,l]
                    +d(i,o)*sigma_func[j,k,m,l]
                    +d(o,j)*sigma_func[i,k,m,l]
                    -d(i,m)*sigma_func[j,k,o,l]
                )
        
                F1 = s_ij * sqrt3 * (
                    -d(m,j) * sigma_func[i,k,o,l]
                    + d(i,o) * sigma_func[j,k,m,l]
                    + d(o,j) * sigma_func[i,k,m,l]
                    - d(i,m) * sigma_func[j,k,o,l]
                )
                
                F2 = s_mo * sqrt3 * (
                    d(m,j) * sigma_func[i,k,o,l]
                    - d(i,o) * sigma_func[j,k,m,l]
                    + d(o,j) * sigma_func[i,k,m,l]
                    - d(i,m) * sigma_func[j,k,o,l]
                )
                
               
        
                A = de + prefac_base*A1
                B = prefac_base*F1
                C = prefac_base*F2
                D = de + prefac_base*A2
        
                if abs(A) > sparse_tol:
                    results.append((2*leftindex, 2*rightindex, A))
                if abs(B) > sparse_tol:
                    results.append((2*leftindex, 2*rightindex+1, B))
                if abs(C) > sparse_tol:
                    results.append((2*leftindex+1, 2*rightindex, C))
                if abs(D) > sparse_tol:
                    results.append((2*leftindex+1, 2*rightindex+1, D))
    
        return results
    
    @staticmethod
    def compute_wing_block(args):
        """
        Construct the spin-adapted sparse MCDE effective Hamiltonian coupling terms for
        :meth:`spinAdaptedMCDESparseParallel`.
        
        Parameters:
            args : 
                list of parameters for the construction of a part of the coupling terms.
                (chunk, nspace_spatials, nBas, mo_en, nO, sparse_tol, sigma_func, datatype, sqrt)
                - chunk: list of indices of three-particle basis states used to determine the rows over which to calculate the coupling terms. All columns within these rows are calculated. (list(int))
                - nspace_spatials: list of three-particle basis states. (np.array)
                - nBas: number of one-particle states. (int)
                - mo_en: one-particle energies. (np.array)
                - nO: number of occupied one-particle states. (int)
                - sparse_tol: tolerance of sparsity. (np.float)
                - sigma_func: three-particle self-energy. (np.array)
                - datatype: np.float32 or np.float64, for the data stored in the matrix elements. (np.datatype)
                - sqrt: square root function supporting `datatype`. (function) 
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian chunk in sparse CSR format. (scipy.sparse.csr_matrix)
        
                
        See Also:
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -compute_body_block :
            computes blocks of the spin-adapted sparse MCDE effective Hamiltonian body.
        """        
        (chunk, nspace_spatials, nBas, mo_en, nO, sparse_tol, sigma_func, datatype, sqrt) = args
    
        d = lambda a,b: 1 if a==b else 0
    
        
        results = []
        
        sqrt2=sqrt(.5)
        pref4=sqrt(3/2)
        for leftindex in chunk:
            i, j, l = nspace_spatials[leftindex]
            for rightindex,m in enumerate(np.arange(nBas)):
                
                pref=((sqrt2**d(i,j))*sqrt2).astype(datatype)
                
                S1 = sigma_func[i, j, l, m]
                S2 = sigma_func[i, j, m, l]
                
              
                C3 = pref * (S1 + S2)
                C4 = pref4 * (S1 - S2)

                if abs(C3) > sparse_tol:
                    results.append((2*leftindex,rightindex,C3))
                if abs(C4) > sparse_tol:
                    results.append((2*leftindex+1,rightindex,C4))

        return results

    def spinAdaptedMCDESparseParallel(self,secondBorn=False):
        """
        EXPERIMENTAL:
        Construct the spin-adapted sparse MCDE effective Hamiltonian by parallelizing
        the construction of parts of the effective Hamiltonian. The function is
        currently under development.
        
        This method transforms the spin-orbital three-particle basis into a
        spin-adapted spatial-orbital basis and constructs the corresponding
        MCDE effective Hamiltonian in dense matrix format. The resulting matrix
        contains the one-particle sector, the spin-adapted three-particle sector,
        and the coupling between them.
        
        The spin-adapted basis is generated by collapsing spin-orbital indices
        onto spatial-orbital indices and removing duplicate configurations.
        For each spatial configuration, singlet-coupled and triplet-coupled
        three-particle states are constructed, yielding two spin-adapted states
        per spatial basis function.
        
        The effective Hamiltonian is assembled in block form,
        
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & V^\dagger \\\\
        V & H_{3p}
        \\end{pmatrix}
        \]
        
        where $H_{1p}$ is the one-particle block, $H_{3p}$ is the
        spin-adapted three-particle block, and $V$ contains the coupling
        between the one- and three-particle sectors.
        
        Matrix elements smaller than `self.sparse_tol` are omitted during
        construction. After assembly, elements below `self.zero_tol` are
        removed and isolated diagonal states may optionally be eliminated using
        `self.AuxillaryFunctions.remove_isolated_diagonals_sparse`.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian in sparse CSR format. (scipy.sparse.csr_matrix)
        
        Notes:
            The size of the resulting Hamiltonian is
            
            \[
            N_{\mathrm{eff}}
            =
            N_{\mathrm{1p}}
            + 2 N_{\mathrm{3p}},
            \]
            
            where $N_{\mathrm{1p}}$ is the number of one-particle basis
            functions and $N_{\mathrm{3p}}$ is the number of unique spatial
            three-particle configurations.
            
            The factor of two arises from the two spin-adapted coupling channels
            associated with each spatial three-particle configuration.

            The body and coupling parts are separated into chunks, which are calculated
            parallely using :meth:`ProcessPoolExecutor`. The actual construction happens
            in the functions :meth:`compute_body_block` and :meth:`compute_wing_block`.
        
            The method updates the internal attribute
            `self.nspace_spatials_MCDE` to reflect the reduced spin-adapted basis
            after any pruning operations.
        
        See Also:
            -spinAdaptedMCDE :
            Dense spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparse :
            Very fast, but memory expensive dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseChunks :
            A speed and memory balanced implementation of the dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDEwithWSparse :
            like spinAdaptedMCDESparseOrig, but with the exchange V switched with W.

            -spinAdaptedMCDESparseOrig :
            Slow sparse spin-adapted MCDE Hamiltonian construction.
        """
        self.status()
        self.verbose3("Spin transformed MCDE sparse")
        self.verbose3("Second Born? "+str(secondBorn))
        
        datatype=self.data_type_sparse
        
        def sqrt(x):
            return np.sqrt(x).astype(datatype)
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        
        
        nspace = np.array(nspace_spatials)   # shape (N,3)
        
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))
        
        self.verbose3("Length of 3-particle basis: " + str(len(nspace_spatials)))
        self.verbose4(nspace_spatials)
        
        sigma=self.eri_mo_gabi.astype(datatype)
        
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=lil_matrix(np.diag(ray))
        
        # create chunks
        n_workers = os.cpu_count()
        n = len(nspace_spatials)
        chunk_size = (n + n_workers - 1) // n_workers  # ceil division

        chunks = [
            list(range(i, min(i + chunk_size, n)))
            for i in range(0, n, chunk_size)
        ]
        
        tasks = [
            (chunk, nspace_spatials, self.mo_en.astype(datatype), self.nO,
             self.sparse_tol, sigma, datatype, self.sqrt)
            for chunk in chunks
        ]
        
        all_results = []
        
        
        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(MCDE.compute_body_block, t) for t in tasks]
        
            for f in as_completed(futures):
                all_results.extend(f.result())
        
        body = lil_matrix((len(nspace_spatials)*2, 2*len(nspace_spatials)), dtype=datatype)

        for r, c, v in all_results:
            body[r, c] = v

        tasks = [
            (chunk, nspace_spatials, self.nBas, self.mo_en, self.nO,
             self.sparse_tol, sigma, datatype, self.sqrt)
            for chunk in chunks
        ]
        
        all_results = []
        
        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(MCDE.compute_wing_block, t) for t in tasks]
        
            for f in as_completed(futures):
                all_results.extend(f.result())
        
        wing = lil_matrix((len(nspace_spatials)*2,len(ray)),dtype=datatype)
        
        for r, c, v in all_results:
            wing[r, c] = v
        
        H3upd = scipy.sparse.bmat([[head, wing.T],
              [wing, body]], format='csr',dtype=datatype)
        
        self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
     
        return H3upd

    def spinAdaptedMCDESparse(self,secondBorn=False):
        """
        Construct the spin-adapted dense MCDE effective Hamiltonian,
        which is the fastest implementation of the effective Hamiltonian, yet the
        most memory hungry.
        
        This method transforms the spin-orbital three-particle basis into a
        spin-adapted spatial-orbital basis and constructs the corresponding
        MCDE effective Hamiltonian in dense matrix format. The resulting matrix
        contains the one-particle sector, the spin-adapted three-particle sector,
        and the coupling between them.
        
        The spin-adapted basis is generated by collapsing spin-orbital indices
        onto spatial-orbital indices and removing duplicate configurations.
        For each spatial configuration, singlet-coupled and triplet-coupled
        three-particle states are constructed, yielding two spin-adapted states
        per spatial basis function.
        
        The effective Hamiltonian is assembled in block form,
        
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & V^\dagger \\\\
        V & H_{3p}
        \\end{pmatrix}
        \]
        
        where $H_{1p}$ is the one-particle block, $H_{3p}$ is the
        spin-adapted three-particle block, and $V$ contains the coupling
        between the one- and three-particle sectors.
        
        Matrix elements smaller than `self.sparse_tol` are omitted during
        construction. After assembly, elements below `self.zero_tol` are
        removed and isolated diagonal states may optionally be eliminated using
        `self.AuxillaryFunctions.remove_isolated_diagonals_sparse`.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian in sparse CSR format. (scipy.sparse.csr_matrix)
        
        Notes:
            The size of the resulting Hamiltonian is
            
            \[
            N_{\mathrm{eff}}
            =
            N_{\mathrm{1p}}
            + 2 N_{\mathrm{3p}},
            \]
            
            where $N_{\mathrm{1p}}$ is the number of one-particle basis
            functions and $N_{\mathrm{3p}}$ is the number of unique spatial
            three-particle configurations.
            
            The factor of two arises from the two spin-adapted coupling channels
            associated with each spatial three-particle configuration.

            The Hamiltonian blocks are initially
            stored as dense NumPy arrays before being assembled and converted
            into CSR sparse format.
        
            The method updates the internal attribute
            `self.nspace_spatials_MCDE` to reflect the reduced spin-adapted basis
            after any pruning operations.
        
        See Also:
            -spinAdaptedMCDE :
            Dense spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparseChunks :
            A speed and memory balanced implementation of the dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDEwithWSparse :
            like spinAdaptedMCDESparseOrig, but with the exchange V switched with W.

            -spinAdaptedMCDESparseOrig :
            Slow sparse spin-adapted MCDE Hamiltonian construction.
        """
        self.status()
        self.verbose3("Spin transformed MCDE sparse")
        self.verbose3("Second Born? "+str(secondBorn))
        
        datatype=self.data_type_sparse
        
        #  small number
        def sqrt(x):
            return np.sqrt(x).astype(datatype)
        
        def check32(arr):
            prod=np.prod(arr.shape)
            res=(prod*4==arr.nbytes)
            if res:
                print("Is 32")
            else:
                print("Is not 32, its ",type(arr))
                print("Size: ",arr.nbytes)
                print("Theory: ", prod*4)
                sys.exit()
                
        def check16(arr):
            return None
            prod=np.prod(arr.shape)
            res=(prod*2==arr.nbytes)
            if res:
                print("Is 16")
            else:
                print("Is not 16, its ",type(arr))
                print("Size: ",arr.nbytes)
                print("Theory: ", prod*2)
                sys.exit()
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        nspace = np.array(nspace_spatials)   # shape (N,3)
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))

        # head
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=np.diag(ray).astype(datatype)
        
        # check32(head)

        nBasspace=np.arange(self.nBas)
        mwing = nBasspace[None, :]

        i = nspace[:, 0]
        j = nspace[:, 1]
        l = nspace[:, 2]
        
        m = nspace[:, 0]
        o = nspace[:, 1]
        k = nspace[:, 2]
        
        iL = i[:, None]
        jL = j[:, None]
        lL = l[:, None]
        
        mR = m[None, :]
        oR = o[None, :]
        kR = k[None, :]
        
        dim = (iL == mR).astype(datatype)
        djo = (jL == oR).astype(datatype)
        dlk = (lL == kR).astype(datatype)
        
        dmj = (mR == jL).astype(datatype)
        dio = (iL == oR).astype(datatype)
        doj = (oR == jL).astype(datatype)
        
        ei = self.mo_en[i].astype(datatype)
        ej = self.mo_en[j].astype(datatype)
        el = self.mo_en[l].astype(datatype)
        
        eiL = ei[:, None]
        ejL = ej[:, None]
        elL = el[:, None]
        
        check16(dlk)
        
        de = ((eiL - (elL - ejL)) * dim * djo * dlk).astype(datatype)
      
        # check32(de)
        #memory expensive!
        N=self.nBas
        
        sigma=self.eri_mo_gabi.astype(datatype)
        
        
        
        S_ijom = sigma[iL, jL, oR, mR]
        S_ijmo = sigma[iL, jL, mR, oR]
        S_iklo = sigma[iL, kR, lL, oR]
        S_ikol = sigma[iL, kR, oR, lL]
        S_jklm = sigma[jL, kR, lL, mR]
        S_jkml = sigma[jL, kR, mR, lL]
        S_iklm = sigma[iL, kR, lL, mR]
        S_ikml = sigma[iL, kR, mR, lL]
        S_jklo = sigma[jL, kR, lL, oR]
        S_jkol = sigma[jL, kR, oR, lL]
        
        
        
        sqrt2 = sqrt(0.5)
        sqrt3 = (sqrt(3.0) / 2.0).astype(datatype)
        

        
        s_mo = np.where(mR != oR, 1.0, sqrt2).astype(datatype)
        s_ij = np.where(iL != jL, 1.0, sqrt2).astype(datatype)
        
        # check32(s_mo)
        
        prefacA1=datatype(0.5)
        prefacA2=datatype(1.5)
        
        A1 = s_mo * s_ij * (
            -dlk * (S_ijom + S_ijmo)
            + dmj * (S_iklo - prefacA1 * S_ikol)
            + dio * (S_jklm - prefacA1 * S_jkml)
            + doj * (S_iklm - prefacA1 * S_ikml)
            + dim * (S_jklo - prefacA1 * S_jkol)
        )
        check16(dmj * (S_iklo - prefacA1 * S_ikol))
        check16(A1)
        
        A2 = (
            -dlk * (S_ijom - S_ijmo)
            - dmj * (S_iklo - prefacA2 * S_ikol)
            - dio * (S_jklm - prefacA2 * S_jkml)
            + doj * (S_iklm - prefacA2 * S_ikml)
            + dim * (S_jklo - prefacA2 * S_jkol)
        )
        
        check16(A2)
        
        F1 = s_ij * sqrt3 * (
            -dmj * S_ikol
            + dio * S_jkml
            + doj * S_ikml
            - dim * S_jkol
        )
        #
        check16(F1)
        
        F2 = s_mo * sqrt3 * (
            dmj * S_ikol
            - dio * S_jkml
            + doj * S_ikml
            - dim * S_jkol
        )
        

        
        fi = (i < self.nO).astype(np.int32)
        fj = (j < self.nO).astype(np.int32)
        fl = (l < self.nO).astype(np.int32)
        
        fiL = fi[:, None]
        fjL = fj[:, None]
        flL = fl[:, None]
        
        prefac = (-((1-fiL)*(1-fjL)*flL - fiL*fjL*(1-flL))).astype(datatype)
        
        
        
        A = de + prefac * A1
        B = prefac * F1
        C = prefac * F2
        D = de + prefac * A2
        
  
        N = len(nspace)

        body = np.zeros((2*N, 2*N),dtype=datatype)
        
        body[0::2, 0::2] = A
        body[0::2, 1::2] = B
        body[1::2, 0::2] = C
        body[1::2, 1::2] = D
        
        #wing
        pref4=sqrt(3/2)
        pref=(np.where(iL==jL,sqrt2,1.0)*sqrt2).astype(datatype)
        
        S1 = sigma[iL, jL, lL, mwing]
        S2 = sigma[iL, jL, mwing, lL]
        
      
        C3 = pref * (S1 + S2)
        C4 = pref4 * (S1 - S2)
        
        
        
      
        wing = np.zeros((2*len(nspace), self.nBas),dtype=datatype)

        wing[0::2, :] = C3
        wing[1::2, :] = C4
        
        
        body[np.abs(body) < self.sparse_tol] = 0.0
        head[np.abs(head) < self.sparse_tol] = 0.0
        wing[np.abs(wing) < self.sparse_tol] = 0.0
        # body_sparse = csr_matrix(body)
        # print(wing.shape)
        # print(body.shape)
        # print(head.shape)
        
        
        H3upd=scipy.sparse.bmat([[head,np.transpose(wing)],[wing,body]], format='csr', dtype=datatype)
        
        # check16(H3upd)
        
        H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
        
        self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        
        
        return H3upd
    
    

    def spinAdaptedMCDEOperator(self, secondBorn=False):
        """
        Matrix-free version of `spinAdaptedMCDESparse` (MCDE part, Appendix A): returns an `MCDEOperator`, a
        `scipy.sparse.linalg.LinearOperator` with the same basis and ordering, which evaluates products H @ x from
        the two-electron integrals without building the matrix. Memory is that of a few integral blocks (the largest
        has nV**4 elements) instead of the matrix; construction takes seconds. Use it with `LanczosSpectrum`.

        The three-particle space is `self.nspace` (spin-orbital configurations, e.g. from `g03spaceSelection`),
        reduced to spatial configurations exactly as in `spinAdaptedMCDESparse`. All products are in float64 and no
        elements are dropped (no `sparse_tol`). `self.nspace_spatials_MCDE` is set to the labels of all basis
        states in basis order (also the decoupled D2 states with i = j, whose diagonal is zero if
        `self.remove_single_values`).

        Parameters:
            secondBorn : if True, the second-Born effective Hamiltonian (no three-particle interaction, virtual
                         energies shifted by `self.shift_virtual_energy` in the three-particle diagonal), as built by
                         `spinAdaptedMCDESparseOrig(True)` (`spinAdaptedMCDESparse` ignores secondBorn) (bool)

        Returns:
            MCDEOperator of shape (nBas + 2 N3, nBas + 2 N3)
        """
        if getattr(self, "nspace", None) is None:
            self.nspace = self.g03spaceSelection()
        sp3 = np.asarray(self.nspace, dtype=np.int64).reshape(-1, 3) // 2
        key = (sp3[:, 0] * self.nBas + sp3[:, 1]) * self.nBas + sp3[:, 2]
        _, first = np.unique(key, return_index=True)
        triples = sp3[np.sort(first)]
        if secondBorn:
            op = MCDEOperator(self.mo_en, self.eri_mo, self.nO, triples, zero_isolated=self.remove_single_values,
                              blocks=["e1p", "e3p", "wing"], virtual_shift=self.shift_virtual_energy)
        else:
            op = MCDEOperator(self.mo_en, self.eri_mo, self.nO, triples, zero_isolated=self.remove_single_values)
        self.nspace_spatials_MCDE = MCDE.Nspace(np.arange(self.nBas), np.repeat(triples, 2, axis=0))
        if secondBorn:
            self.nspace_spatials_SB = self.nspace_spatials_MCDE
        self.timed("Creating matrix-free spin-adapted MCDE operator", 2)
        return op

    def spinAdaptedMCDESparseChunks(self,secondBorn=False):
        """
        Construct the spin-adapted dense MCDE effective Hamiltonian in chunks,
        thus saving memory on the expenses of construction time.
        
        This method transforms the spin-orbital three-particle basis into a
        spin-adapted spatial-orbital basis and constructs the corresponding
        MCDE effective Hamiltonian in dense matrix format. The resulting matrix
        contains the one-particle sector, the spin-adapted three-particle sector,
        and the coupling between them.
        
        The spin-adapted basis is generated by collapsing spin-orbital indices
        onto spatial-orbital indices and removing duplicate configurations.
        For each spatial configuration, singlet-coupled and triplet-coupled
        three-particle states are constructed, yielding two spin-adapted states
        per spatial basis function.
        
        The effective Hamiltonian is assembled in block form,
        
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & V^\dagger \\\\
        V & H_{3p}
        \\end{pmatrix}
        \]
        
        where $H_{1p}$ is the one-particle block, $H_{3p}$ is the
        spin-adapted three-particle block, and $V$ contains the coupling
        between the one- and three-particle sectors.
        
        Matrix elements smaller than `self.sparse_tol` are omitted during
        construction. After assembly, elements below `self.zero_tol` are
        removed and isolated diagonal states may optionally be eliminated using
        `self.AuxillaryFunctions.remove_isolated_diagonals_sparse`.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian in sparse CSR format. (scipy.sparse.csr_matrix)
        
        Notes:
            The size of the resulting Hamiltonian is
            
            \[
            N_{\mathrm{eff}}
            =
            N_{\mathrm{1p}}
            + 2 N_{\mathrm{3p}},
            \]
            
            where $N_{\mathrm{1p}}$ is the number of one-particle basis
            functions and $N_{\mathrm{3p}}$ is the number of unique spatial
            three-particle configurations.
            
            The factor of two arises from the two spin-adapted coupling channels
            associated with each spatial three-particle configuration.

            The chunk size is determined automatically from the number of unique
            spatial configurations and is limited to a maximum of 5000
            configurations per chunk.

            Although the construction is performed chunk by chunk to reduce
            intermediate memory requirements, the Hamiltonian blocks are initially
            stored as dense NumPy arrays before being assembled and converted
            into CSR sparse format.
        
            The method updates the internal attribute
            `self.nspace_spatials_MCDE` to reflect the reduced spin-adapted basis
            after any pruning operations.
        
        See Also:
            -spinAdaptedMCDE :
            Dense spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparse :
            Very fast, but memory expensive dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDEwithWSparse :
            like spinAdaptedMCDESparseOrig, but with the exchange V switched with W.

            -spinAdaptedMCDESparseOrig :
            Slow sparse spin-adapted MCDE Hamiltonian construction.
        """
        self.status()
        self.verbose3("Spin transformed MCDE sparse")
        self.verbose3("Second Born? "+str(secondBorn))
        
        datatype=self.data_type_sparse
        
        #  small number
        def sqrt(x):
            return np.sqrt(x).astype(datatype)
        
        def check32(arr):
            prod=np.prod(arr.shape)
            res=(prod*4==arr.nbytes)
            if res:
                print("Is 32")
            else:
                print("Is not 32, its ",type(arr))
                print("Size: ",arr.nbytes)
                print("Theory: ", prod*4)
                sys.exit()
                
        def check16(arr):
            return None
            prod=np.prod(arr.shape)
            res=(prod*2==arr.nbytes)
            if res:
                print("Is 16")
            else:
                print("Is not 16, its ",type(arr))
                print("Size: ",arr.nbytes)
                print("Theory: ", prod*2)
                sys.exit()
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        nspaceFull = np.array(nspace_spatials)   # shape (N,3)
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))

        # head
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=np.diag(ray).astype(datatype)
        
        # check32(head)

        nBasspace=np.arange(self.nBas)
        mwing = nBasspace[None, :]
        
        N = len(nspaceFull)
        chunk_size = max(N//100,2)
        chunk_size = 5000 if chunk_size > 5000 else chunk_size
        
        nchunks = [
            (i, i + len(nspaceFull[i:i+chunk_size]), nspaceFull[i:i+chunk_size])
            for i in range(0, len(nspaceFull), chunk_size)
        ]
        
        body = np.zeros((2*N, 2*N),dtype=datatype)
          
        wing = np.zeros((2*len(nspaceFull), self.nBas),dtype=datatype)
        
        def speedUpCore(nspaceL,nspaceR):
            
            i = nspaceL[:, 0]
            j = nspaceL[:, 1]
            l = nspaceL[:, 2]
            
            m = nspaceR[:, 0]
            o = nspaceR[:, 1]
            k = nspaceR[:, 2]
            
            iL = i[:, None]
            jL = j[:, None]
            lL = l[:, None]
            
            mR = m[None, :]
            oR = o[None, :]
            kR = k[None, :]
            
            dim = (iL == mR).astype(datatype)
            djo = (jL == oR).astype(datatype)
            dlk = (lL == kR).astype(datatype)
            
            dmj = (mR == jL).astype(datatype)
            dio = (iL == oR).astype(datatype)
            doj = (oR == jL).astype(datatype)
            
            ei = self.mo_en[i].astype(datatype)
            ej = self.mo_en[j].astype(datatype)
            el = self.mo_en[l].astype(datatype)
            
            eiL = ei[:, None]
            ejL = ej[:, None]
            elL = el[:, None]
            
            # check16(dlk)
            
            de = ((eiL - (elL - ejL)) * dim * djo * dlk).astype(datatype)
          
            # check32(de)
            #memory expensive!
            
            sigma=self.eri_mo_gabi.astype(datatype)

            
            S_ijom = sigma[iL, jL, oR, mR]
            S_ijmo = sigma[iL, jL, mR, oR]
            S_iklo = sigma[iL, kR, lL, oR]
            S_ikol = sigma[iL, kR, oR, lL]
            S_jklm = sigma[jL, kR, lL, mR]
            S_jkml = sigma[jL, kR, mR, lL]
            S_iklm = sigma[iL, kR, lL, mR]
            S_ikml = sigma[iL, kR, mR, lL]
            S_jklo = sigma[jL, kR, lL, oR]
            S_jkol = sigma[jL, kR, oR, lL]
            
            
            
            sqrt2 = sqrt(0.5)
            sqrt3 = (sqrt(3.0) / 2.0).astype(datatype)
            

            
            s_mo = np.where(mR != oR, 1.0, sqrt2).astype(datatype)
            s_ij = np.where(iL != jL, 1.0, sqrt2).astype(datatype)
            
            # check32(s_mo)
            
            prefacA1=datatype(0.5)
            prefacA2=datatype(1.5)
            
            A1 = s_mo * s_ij * (
                -dlk * (S_ijom + S_ijmo)
                + dmj * (S_iklo - prefacA1 * S_ikol)
                + dio * (S_jklm - prefacA1 * S_jkml)
                + doj * (S_iklm - prefacA1 * S_ikml)
                + dim * (S_jklo - prefacA1 * S_jkol)
            )
            # check16(dmj * (S_iklo - prefacA1 * S_ikol))
            # check16(A1)
            
            A2 = (
                -dlk * (S_ijom - S_ijmo)
                - dmj * (S_iklo - prefacA2 * S_ikol)
                - dio * (S_jklm - prefacA2 * S_jkml)
                + doj * (S_iklm - prefacA2 * S_ikml)
                + dim * (S_jklo - prefacA2 * S_jkol)
            )
            
            # check16(A2)
            
            F1 = s_ij * sqrt3 * (
                -dmj * S_ikol
                + dio * S_jkml
                + doj * S_ikml
                - dim * S_jkol
            )
            #
            # check16(F1)
            
            F2 = s_mo * sqrt3 * (
                dmj * S_ikol
                - dio * S_jkml
                + doj * S_ikml
                - dim * S_jkol
            )
            
            fi = (i < self.nO).astype(np.int32)
            fj = (j < self.nO).astype(np.int32)
            fl = (l < self.nO).astype(np.int32)
            
            fiL = fi[:, None]
            fjL = fj[:, None]
            flL = fl[:, None]
            
            prefac = (-((1-fiL)*(1-fjL)*flL - fiL*fjL*(1-flL))).astype(datatype)

            A = de + prefac * A1
            B = prefac * F1
            C = prefac * F2
            D = de + prefac * A2
            
            pref4=sqrt(3/2)
            pref=(np.where(iL==jL,sqrt2,1.0)*sqrt2).astype(datatype)
            
            S1 = sigma[iL, jL, lL, mwing]
            S2 = sigma[iL, jL, mwing, lL]
            
          
            C3 = pref * (S1 + S2)
            C4 = pref4 * (S1 - S2)
            
            
            
            return A,B,C,D,C3,C4
        
        
        
        for tchunkL in nchunks:
            for tchunkR in nchunks:
                
                (indexL0, indexL1, chunkL) = tchunkL
                (indexR0, indexR1, chunkR) = tchunkR
                
                # indexL0=indexL
                # indexL1=indexL+chunk_size
                # indexR0=indexR
                # indexR1=indexR+chunk_size
                
                A,B,C,D,C3,C4=speedUpCore(chunkL,chunkR)
                
                r0 = 2 * indexL0
                r1 = 2 * indexL1
                c0 = 2 * indexR0
                c1 = 2 * indexR1
                
                # even-even (A)
                body[r0:r1:2, c0:c1:2] = A
                
                # even-odd (B)
                body[r0:r1:2, c0+1:c1:2] = B
                
                # odd-even (C)
                body[r0+1:r1:2, c0:c1:2] = C
                
                # odd-odd (D)
                body[r0+1:r1:2, c0+1:c1:2] = D
                
                wing[r0:r1:2, :] = C3
                wing[r0+1:r1:2, :] = C4     
 
        body[np.abs(body) < self.sparse_tol] = 0.0
        head[np.abs(head) < self.sparse_tol] = 0.0
        wing[np.abs(wing) < self.sparse_tol] = 0.0
        # body_sparse = csr_matrix(body)
        # print(wing.shape)
        # print(body.shape)
        # print(head.shape)
        
        
        H3upd=scipy.sparse.bmat([[head,np.transpose(wing)],[wing,body]], format='csr', dtype=datatype)
        
        # check16(H3upd)
        
        H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
        
        self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        
        
        return H3upd
    
    
    
    def spinAdaptedMCDESparseOrig(self,secondBorn=False):
        """
        Construct the spin-adapted sparse MCDE effective Hamiltonian.
        
        This method transforms the spin-orbital three-particle basis into a
        spin-adapted spatial-orbital basis and constructs the corresponding
        MCDE effective Hamiltonian in sparse matrix format. The resulting matrix
        contains the one-particle sector, the spin-adapted three-particle sector,
        and the coupling between them.
        
        The spin-adapted basis is generated by collapsing spin-orbital indices
        onto spatial-orbital indices and removing duplicate configurations.
        For each spatial configuration, singlet-coupled and triplet-coupled
        three-particle states are constructed, yielding two spin-adapted states
        per spatial basis function.
        
        The effective Hamiltonian is assembled in block form,
        
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        H_{1p} & V^\dagger \\\\
        V & H_{3p}
        \\end{pmatrix}
        \]
        
        where $H_{1p}$ is the one-particle block, $H_{3p}$ is the
        spin-adapted three-particle block, and $V$ contains the coupling
        between the one- and three-particle sectors.
        
        Matrix elements smaller than `self.sparse_tol` are omitted during
        construction. After assembly, elements below `self.zero_tol` are
        removed and isolated diagonal states may optionally be eliminated using
        `self.AuxillaryFunctions.remove_isolated_diagonals_sparse`.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian in sparse CSR format. (scipy.sparse.csr_matrix)
        
        Notes:
            The size of the resulting Hamiltonian is
            
            \[
            N_{\mathrm{eff}}
            =
            N_{\mathrm{1p}}
            + 2 N_{\mathrm{3p}},
            \]
            
            where $N_{\mathrm{1p}}$ is the number of one-particle basis
            functions and $N_{\mathrm{3p}}$ is the number of unique spatial
            three-particle configurations.
            
            The factor of two arises from the two spin-adapted coupling channels
            associated with each spatial three-particle configuration.
            
            The method updates the internal attribute
            `self.nspace_spatials_MCDE` to reflect the reduced spin-adapted basis
            after any pruning operations.
        
        See Also:
            -spinAdaptedMCDE :
            Dense spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparse :
            Very fast, but memory expensive dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseChunks :
            A speed and memory balanced implementation of the dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDEwithWSparse :
            like spinAdaptedMCDESparseOrig, but with the exchange V switched with W.

            -spinAdaptedMCDESparseOrig :
            Sparse spin-adapted MCDE Hamiltonian construction.
        """
        self.status()
        
        self.verbose3("Spin transformed MCDE sparse")
        self.verbose3("Second Born? "+str(secondBorn))
        
        datatype=self.data_type_sparse
        
        def d(a,b):
            return 1 if a==b else 0
        
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))
        
        self.verbose3("Length of 3-particle basis: " + str(len(nspace_spatials)))
        self.verbose4(nspace_spatials)
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=np.diag(ray)
        
        #create wing
        
        # wing=np.zeros((len(nspace_spatials)*2,len(ray)))
        wing=lil_matrix((len(nspace_spatials)*2,len(ray)),dtype=datatype)
        
        for leftindex,left in enumerate(nspace_spatials):
            [i,j,l]=left
            for rightindex,m in enumerate(np.arange(self.nBas)):
                C3=np.sqrt(.5)**(d(i,j))*np.sqrt(.5)*(self.sigma_mo_gabi(i,j,l,m)+self.sigma_mo_gabi(i,j,m,l))
                C4=np.sqrt(3/2)*(self.sigma_mo_gabi(i,j,l,m)-self.sigma_mo_gabi(i,j,m,l))
                
                wing[2*leftindex,rightindex]=C3
                wing[2*leftindex+1,rightindex]=C4
        
        #create body matrix
        
        if self.mcde:
            # body=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            body=lil_matrix((len(nspace_spatials)*2,2*len(nspace_spatials)),dtype=datatype)
            # bodyHF=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            for leftindex,left in enumerate(nspace_spatials):
                [i,j,l]=left
                
                for rightindex,right in enumerate(nspace_spatials):
                    [m,o,k]=right
                    
                    
                    A1=np.sqrt(.5)**(d(m,o))*np.sqrt(.5)**(d(i,j))*(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)+self.sigma_mo_gabi(i,j,m,o))
                                                                  +d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-.5*self.sigma_mo_gabi(i,k,o,l))
                                                                  +d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-.5*self.sigma_mo_gabi(j,k,m,l))
                                                                  +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-.5*self.sigma_mo_gabi(i,k,m,l))
                                                                  +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-.5*self.sigma_mo_gabi(j,k,o,l)))
                    A2=(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)-self.sigma_mo_gabi(i,j,m,o))
                                                                  -d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-1.5*self.sigma_mo_gabi(i,k,o,l))
                                                                  -d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-1.5*self.sigma_mo_gabi(j,k,m,l))
                                                                  +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-1.5*self.sigma_mo_gabi(i,k,m,l))
                                                                  +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-1.5*self.sigma_mo_gabi(j,k,o,l)))
                    F1=np.sqrt(.5)**(d(i,j))*(np.sqrt(3)/2)*(-d(m,j)*self.sigma_mo_gabi(i,k,o,l)+d(i,o)*self.sigma_mo_gabi(j,k,m,l)
                                                          +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
                                                          -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
                    F2=np.sqrt(.5)**(d(m,o))*(np.sqrt(3)/2)*(d(m,j)*self.sigma_mo_gabi(i,k,o,l)-d(i,o)*self.sigma_mo_gabi(j,k,m,l)
                                                          +d(o,j)*self.sigma_mo_gabi(i,k,m,l)
                                                          -d(i,m)*self.sigma_mo_gabi(j,k,o,l))
                    
                    
                    fi = 0 if (i >= self.nO) else 1
                    fj = 0 if (j >= self.nO) else 1
                    fl = 0 if (l >= self.nO) else 1
                    prefac=-((1-fi)*(1-fj)*fl-fi*fj*(1-fl))
                    
                    ei=self.mo_en[i]+self.virtualShift(i)
                    ej=self.mo_en[j]+self.virtualShift(j)
                    el=self.mo_en[l]+self.virtualShift(l)
                    de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                    
                    A=de+prefac*A1
                    B=prefac*F1
                    C=prefac*F2
                    D=de+prefac*A2
                    
                    if abs(A)>self.sparse_tol:
                        body[2*leftindex,2*rightindex]=A
                    if abs(B)>self.sparse_tol:
                        body[2*leftindex,2*rightindex+1]=B
                    if abs(C)>self.sparse_tol:
                        body[2*leftindex+1,2*rightindex]=C
                    if abs(D)>self.sparse_tol:
                        body[2*leftindex+1,2*rightindex+1]=D
                    
                    # body[2*leftindex,2*rightindex]=de+prefac*A1
                    # body[2*leftindex,2*rightindex+1]=prefac*F1
                    # body[2*leftindex+1,2*rightindex]=prefac*F2
                    # body[2*leftindex+1,2*rightindex+1]=de+prefac*A2
                    
                    # bodyHF[2*leftindex,2*rightindex]=de
                    # bodyHF[2*leftindex+1,2*rightindex+1]=de
                    # H3upd=np.block([[head,np.transpose(wing)],[wing,body]])
            H3upd = scipy.sparse.bmat([[head, wing.T],
                  [wing, body]], format='csr',dtype=datatype)
            # H3upd[H3upd.abs() < self.zero_tol] = 0
            # H3upd.eliminate_zeros()
            mask = np.abs(H3upd.data) < self.zero_tol
            H3upd.data[mask] = 0
            # H3upd=np.where(np.abs(H3upd) < self.zero_tol, 0.0, H3upd)
            H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
            
        if secondBorn:
            # bodySB=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            bodySB=lil_matrix((len(nspace_spatials)*2,2*len(nspace_spatials)),dtype=datatype)
            for leftindex,left in enumerate(nspace_spatials):
                [i,j,l]=left
                
                for rightindex,right in enumerate(nspace_spatials):
                    [m,o,k]=right
                    
                    
                    ei=self.mo_en[i]+self.virtualShift(i)
                    ej=self.mo_en[j]+self.virtualShift(j)
                    el=self.mo_en[l]+self.virtualShift(l)
                    de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                    
                    
                    bodySB[2*leftindex,2*rightindex]=de
                    bodySB[2*leftindex,2*rightindex+1]=0
                    bodySB[2*leftindex+1,2*rightindex]=0
                    bodySB[2*leftindex+1,2*rightindex+1]=de
            # H3SB=np.block([[head,np.transpose(wing)],[wing,bodySB]])
            H3SB=scipy.sparse.bmat([[head,np.transpose(wing)],[wing,bodySB]], format='csr', dtype=datatype)
            mask = np.abs(H3SB.data) < self.zero_tol
            H3SB.data[mask] = 0
            # H3SB=np.where(np.abs(H3SB) < self.zero_tol, 0.0, H3SB)
            # H3SB=H3SB.tocsr()
            H3SB,self.nspace_spatials_SB=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3SB,spaceObj,self.remove_single_values)

        
        
       
       
        
        
        self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        if secondBorn and self.mcde:
            return H3upd,H3SB
        if secondBorn:
            return H3SB
        if self.mcde:
            return H3upd

#%% spin adapted effective Hamiltonian with W replacing V_exchange
    def spinAdaptedMCDEwithWSparse(self,secondBorn=False):
        """
        Construct the spin-adapted sparse MCDE effective Hamiltonian with the 
        direct-$eh$ and direct- and exchange-$pp$ two electron integrals $V$ replaced
        by $W$ defined in `self.eri_mo_gabi_W`.
        
        The method works analogously to `self.spinAdaptedMCDESparseOrig`.
        
        Parameters:
            secondBorn : 
                Flag indicating whether the Second-Born approximation is used.
                This parameter is currently only employed for logging and consistency
                with other MCDE construction routines. Default is `False`. (bool, optional)
        
        Returns:
            matrix:
                Spin-adapted MCDE effective Hamiltonian in sparse CSR format. (scipy.sparse.csr_matrix)
        
        
        
        See Also:
            -spinAdaptedMCDE :
            Dense spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparse :
            Very fast, but memory expensive dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseChunks :
            A speed and memory balanced implementation of the dense spin-adapted MCDE implementation.
            
            -spinAdaptedMCDESparseOrig :
            Slow sparse spin-adapted MCDE Hamiltonian construction.
            
            -spinAdaptedMCDESparseParallel :
            Parallelized verson of dense spin-adapted MCDE implementation.
        """
        # is W defined?
        self.status()
        if self.eri_mo_gabi_W is None:
            self.verbose1("No W defined, proceed with unscreened V.")
            return self.spinAdaptedMCDESparse(secondBorn)
        
        self.verbose3("Spin transformed MCDE sparse")
        self.verbose3("Second Born? "+str(secondBorn))
        
        datatype=self.data_type_sparse
        
        def d(a,b):
            return 1 if a==b else 0
        
        
        #transform spinorbitals to spatial orbitals
        nspace_spatials0=[]
        for entry in self.nspace:
            nspace_spatials0.append([entry[0]//2,entry[1]//2,entry[2]//2])
        #remove duplicates
        seen = set()
        nspace_spatials = []
        for item in nspace_spatials0:
            t = tuple(item)
            if t not in seen:
                seen.add(t)
                nspace_spatials.append(item)
        
        spaceObj=MCDE.Nspace(np.arange(self.nBas),np.repeat(nspace_spatials,2,axis=0))
        
        self.verbose3("Length of 3-particle basis: " + str(len(nspace_spatials)))
        self.verbose4(nspace_spatials)
        ray=[]
        for i in range(self.nBas):
            ray.append(self.mo_en[i])
        head=np.diag(ray)
        
        #create wing
        
        # wing=np.zeros((len(nspace_spatials)*2,len(ray)))
        wing=lil_matrix((len(nspace_spatials)*2,len(ray)),dtype=datatype)
        
        for leftindex,left in enumerate(nspace_spatials):
            [i,j,l]=left
            for rightindex,m in enumerate(np.arange(self.nBas)):
                C3=np.sqrt(.5)**(d(i,j))*np.sqrt(.5)*(self.sigma_mo_gabi(i,j,l,m)+self.sigma_mo_gabi_W(i,j,m,l))
                C4=np.sqrt(3/2)*(self.sigma_mo_gabi(i,j,l,m)-self.sigma_mo_gabi_W(i,j,m,l))
                
                wing[2*leftindex,rightindex]=C3
                wing[2*leftindex+1,rightindex]=C4
        
        #create body matrix
        
        if self.mcde:
            # body=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            body=lil_matrix((len(nspace_spatials)*2,2*len(nspace_spatials)),dtype=datatype)
            # bodyHF=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            for leftindex,left in enumerate(nspace_spatials):
                [i,j,l]=left
                
                for rightindex,right in enumerate(nspace_spatials):
                    [m,o,k]=right
                    
                    
                    A1=np.sqrt(.5)**(d(m,o))*np.sqrt(.5)**(d(i,j))*(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)+self.sigma_mo_gabi_W(i,j,m,o))
                                                                  +d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-.5*self.sigma_mo_gabi_W(i,k,o,l))
                                                                  +d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-.5*self.sigma_mo_gabi_W(j,k,m,l))
                                                                  +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-.5*self.sigma_mo_gabi_W(i,k,m,l))
                                                                  +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-.5*self.sigma_mo_gabi_W(j,k,o,l)))
                    A2=(-d(l,k)*(self.sigma_mo_gabi(i,j,o,m)-self.sigma_mo_gabi_W(i,j,m,o))
                                                                  -d(m,j)*(self.sigma_mo_gabi(i,k,l,o)-1.5*self.sigma_mo_gabi_W(i,k,o,l))
                                                                  -d(i,o)*(self.sigma_mo_gabi(j,k,l,m)-1.5*self.sigma_mo_gabi_W(j,k,m,l))
                                                                  +d(o,j)*(self.sigma_mo_gabi(i,k,l,m)-1.5*self.sigma_mo_gabi_W(i,k,m,l))
                                                                  +d(i,m)*(self.sigma_mo_gabi(j,k,l,o)-1.5*self.sigma_mo_gabi_W(j,k,o,l)))
                    F1=np.sqrt(.5)**(d(i,j))*(np.sqrt(3)/2)*(-d(m,j)*self.sigma_mo_gabi_W(i,k,o,l)+d(i,o)*self.sigma_mo_gabi_W(j,k,m,l)
                                                          +d(o,j)*self.sigma_mo_gabi_W(i,k,m,l)
                                                          -d(i,m)*self.sigma_mo_gabi_W(j,k,o,l))
                    F2=np.sqrt(.5)**(d(m,o))*(np.sqrt(3)/2)*(d(m,j)*self.sigma_mo_gabi_W(i,k,o,l)-d(i,o)*self.sigma_mo_gabi_W(j,k,m,l)
                                                          +d(o,j)*self.sigma_mo_gabi_W(i,k,m,l)
                                                          -d(i,m)*self.sigma_mo_gabi_W(j,k,o,l))
                    
                    
                    fi = 0 if (i >= self.nO) else 1
                    fj = 0 if (j >= self.nO) else 1
                    fl = 0 if (l >= self.nO) else 1
                    prefac=-((1-fi)*(1-fj)*fl-fi*fj*(1-fl))
                    
                    ei=self.mo_en[i]+self.virtualShift(i)
                    ej=self.mo_en[j]+self.virtualShift(j)
                    el=self.mo_en[l]+self.virtualShift(l)
                    de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                    
                    A=de+prefac*A1
                    B=prefac*F1
                    C=prefac*F2
                    D=de+prefac*A2
                    
                    if abs(A)>self.sparse_tol:
                        body[2*leftindex,2*rightindex]=A
                    if abs(B)>self.sparse_tol:
                        body[2*leftindex,2*rightindex+1]=B
                    if abs(C)>self.sparse_tol:
                        body[2*leftindex+1,2*rightindex]=C
                    if abs(D)>self.sparse_tol:
                        body[2*leftindex+1,2*rightindex+1]=D
                    
                    # body[2*leftindex,2*rightindex]=de+prefac*A1
                    # body[2*leftindex,2*rightindex+1]=prefac*F1
                    # body[2*leftindex+1,2*rightindex]=prefac*F2
                    # body[2*leftindex+1,2*rightindex+1]=de+prefac*A2
                    
                    # bodyHF[2*leftindex,2*rightindex]=de
                    # bodyHF[2*leftindex+1,2*rightindex+1]=de
                    # H3upd=np.block([[head,np.transpose(wing)],[wing,body]])
            H3upd = scipy.sparse.bmat([[head, wing.T],
                  [wing, body]], format='csr',dtype=datatype)
            # H3upd[H3upd.abs() < self.zero_tol] = 0
            # H3upd.eliminate_zeros()
            mask = np.abs(H3upd.data) < self.zero_tol
            H3upd.data[mask] = 0
            # H3upd=np.where(np.abs(H3upd) < self.zero_tol, 0.0, H3upd)
            H3upd,self.nspace_spatials_MCDE=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3upd,spaceObj,self.remove_single_values)
            
        if secondBorn:
            # bodySB=np.zeros((len(nspace_spatials)*2,2*len(nspace_spatials)))
            bodySB=lil_matrix((len(nspace_spatials)*2,2*len(nspace_spatials)),dtype=datatype)
            for leftindex,left in enumerate(nspace_spatials):
                [i,j,l]=left
                
                for rightindex,right in enumerate(nspace_spatials):
                    [m,o,k]=right
                    
                    
                    ei=self.mo_en[i]+self.virtualShift(i)
                    ej=self.mo_en[j]+self.virtualShift(j)
                    el=self.mo_en[l]+self.virtualShift(l)
                    de=(ei-(el-ej))*d(i,m)*d(j,o)*d(l,k)
                    
                    
                    bodySB[2*leftindex,2*rightindex]=de
                    bodySB[2*leftindex,2*rightindex+1]=0
                    bodySB[2*leftindex+1,2*rightindex]=0
                    bodySB[2*leftindex+1,2*rightindex+1]=de
            # H3SB=np.block([[head,np.transpose(wing)],[wing,bodySB]])
            H3SB=scipy.sparse.bmat([[head,np.transpose(wing)],[wing,bodySB]], format='csr', dtype=datatype)
            mask = np.abs(H3SB.data) < self.zero_tol
            H3SB.data[mask] = 0
            # H3SB=np.where(np.abs(H3SB) < self.zero_tol, 0.0, H3SB)
            # H3SB=H3SB.tocsr()
            H3SB,self.nspace_spatials_SB=self.AuxillaryFunctions.remove_isolated_diagonals_sparse(H3SB,spaceObj,self.remove_single_values)
    
        
        
       
       
        
        
        self.timed("Creating spin Opt eff. Hamiltonian sparse",2)
        
        if secondBorn and self.mcde:
            return H3upd,H3SB
        if secondBorn:
            return H3SB
        if self.mcde:
            return H3upd

#%% How to diagonalize the effective Hamiltonian
    
    def exactDiagonalization(self,matrix):
        """
        Compute the exact diagonalization of a `numpy.array` effective Hamiltonian `matrix`.
        Returns eigenvalues and eigenvectors.
 
        Parameters:
            matrix : effective Hamiltonian as a numpy.array (shape: ($\lambda$,$\lambda$))
            

        Returns:
            evals       : sorted eigenenergies of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$))
            evecs       : sorted column-eigenvectors of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$,$\lambda$))
        """
        evals,evecs=self.AuxillaryFunctions.eig(matrix)

        self.verbose4("Eigenvalues for H effective")
        if self.verbose>=4:
            idx = np.argsort(evals)  # use -eigvals for descending
            eigvals_sorted = evals[idx]
            # eigvecs_sorted = evecs[:, idx]
            for ii in range(len(evals)):
                self.verbose4('%4d      %.5f'%(ii,eigvals_sorted[ii]))
        
        return evals,evecs
    
    def exactDiagonalizationSparse(self,matrix):
        """
        Compute the exact diagonalization of a `scipy.sparse` effective Hamiltonian `matrix`.
        Returns eigenvalues and eigenvectors.
        If `self.reduce_evecs_to_1body`, the three-particle part of the eigenvectors is discarded. It only impacts the memory usage.
 
        Parameters:
            matrix : effective Hamiltonian as a scipy.sparse csr object (shape: ($\lambda$,$\lambda$))
            

        Returns:
            evals       : sorted eigenenergies of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$))
            evecs       : sorted column-eigenvectors of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$,$\lambda$))
        """
        vecstocalc=min(self.do_auto_sparse_basis_threshold,self.estimate_spin_opt_ham)
        self.verbose3(f"Calculating {vecstocalc} eigenvectors")
        if vecstocalc>=self.estimate_spin_opt_ham:
            evals,evecs=self.AuxillaryFunctions.eig(matrix.toarray())
        else:
            evals,evecs=scipy.sparse.linalg.eigsh(matrix,k=vecstocalc, which='LM')
        
        if self.reduce_evecs_to_1body:
            evecs=evecs[:self.nBas]
        self.verbose4("Eigenvalues for H effective")
        if self.verbose>=4:
            idx = np.argsort(evals)  # use -eigvals for descending
            eigvals_sorted = evals[idx]
            # eigvecs_sorted = evecs[:, idx]
            for ii in range(len(evals)):
                self.verbose4('%4d      %.5f'%(ii,eigvals_sorted[ii]))
        self.timed("Calculation of eigenvectors", 3)
        return evals,evecs
    
    def lanczosStartVector(self,length,nbas,start=None):
        """
        Builds the normalized start vector $\\psi_0$ of a Haydock-Lanczos chain (zero three-particle part).

        Parameters:
            length : dimension M of the effective Hamiltonian (int)
            nbas   : number of one-particle basis states (int)
            start  : int i -> unit vector |i> (gives the diagonal element A_ii);
                     array of length nbas or M -> that vector, normalized;
                     None -> legacy uniform vector over the one-particle states. The legacy vector gives
                     N^-1 sum_ij G_ij, which contains off-diagonal elements and depends on the arbitrary
                     signs of the orbitals; it is NOT the spectral function sum_i A_ii.

        Returns:
            s0 : normalized start vector (shape: (M,))
        """
        s0 = np.zeros(length)
        if start is None:
            warnings.warn("Lanczos started from the uniform one-particle vector: the continued fraction is "
                          "N^-1 sum_ij G_ij, not the spectral function sum_i A_ii. Use LanczosSpectrum for the latter.",
                          stacklevel=3)
            s0[:nbas] = 1
        elif np.ndim(start) == 0:
            i = int(start)
            if not 0 <= i < length:
                raise ValueError(f"start index {i} outside 0..{length-1}")
            s0[i] = 1
        else:
            v = np.asarray(start, dtype=float).ravel()
            if v.size == nbas:
                s0[:nbas] = v
            elif v.size == length:
                s0[:] = v
            else:
                raise ValueError(f"start vector has length {v.size}, expected {nbas} or {length}")
        norm = np.linalg.norm(s0)
        if norm == 0:
            raise ValueError("start vector is zero")
        return s0 / norm

    @staticmethod
    def _lanczosEarlyReturn(acoeff,bcoeff,lanczosBasis,returnLanczosVectors=False):
        """Return value of a Lanczos chain that terminates after its first vector (b_1 = 0)."""
        if returnLanczosVectors:
            return acoeff[:1], bcoeff[:1], lanczosBasis[:1]
        return acoeff[:1], bcoeff[:1]

    @staticmethod
    def _asFloat64(matrix):
        """Matrix as float64 (CSR if sparse). A float32 matrix would be converted again in every product.
        A `scipy.sparse.linalg.LinearOperator` (e.g. `MCDEOperator`) is returned unchanged."""
        if isinstance(matrix, sp_linalg.LinearOperator):
            return matrix
        if sp_sparse.issparse(matrix):
            m = matrix.tocsr()
            return m if m.dtype == np.float64 else m.astype(np.float64)
        return np.asarray(matrix, dtype=np.float64)

    @staticmethod
    def _lanczosChain(H, s0, maxiter, tol, reorthogonalize=True, store=False, check=None):
        """
        Core Lanczos recursion from the normalized vector `s0`.

        Returns a (length n), b (length n, b[0] = 0) and, if `store` or `reorthogonalize`, the Lanczos vectors (n, M).
        With `reorthogonalize`, every new vector is orthogonalized against all previous ones by classical
        Gram-Schmidt applied twice (BLAS matrix-vector products), and the chain length is at most M.
        `check` = (omega_array, eta, rtol, every): every `every` steps the continued fraction is evaluated on
        omega_array; the chain stops when two consecutive evaluations both changed by less than
        rtol * max(A) (spectrum converged at this broadening and on this grid).
        """
        M = H.shape[0]
        if reorthogonalize:
            maxiter = min(maxiter, M)
        a = np.zeros(maxiter)
        b = np.zeros(maxiter)
        keep = reorthogonalize or store
        V = np.empty((maxiter, M)) if keep else None   # pages are only touched when written
        v = np.array(s0, dtype=np.float64)
        v_prev = np.zeros(M)
        beta = 0.0
        n = 0
        A_prev, n_ok = None, 0
        for k in range(maxiter):
            if keep:
                V[k] = v
            w = H @ v
            a[k] = v @ w
            n = k + 1
            if n == maxiter:
                break
            if check is not None and n % check[3] == 0:
                A_now = MCDE.AA_Lanczos(check[0], check[1], a[:n], b[:n])[:, 1]
                if A_prev is not None and np.abs(A_now - A_prev).max() <= check[2] * A_now.max():
                    n_ok += 1
                    if n_ok >= 2:
                        break
                else:
                    n_ok = 0
                A_prev = A_now
            w -= a[k] * v
            if k:
                w -= beta * v_prev
            if reorthogonalize:
                for _ in range(2):
                    w -= V[:n].T @ (V[:n] @ w)
            beta = np.linalg.norm(w)
            if beta < tol:
                break
            b[k + 1] = beta
            v_prev, v = v, w / beta
        return a[:n], b[:n], (V[:n] if keep else None)

    @staticmethod
    def _lanczosChainsBatched(H, S0, maxiter, tol, reorthogonalize=True, check=None):
        """
        Several independent Lanczos chains (one per column of the normalized start vectors S0, shape (M, p)) run in
        lockstep, so that every step needs one product H @ [v_1 ... v_p] (efficient for sparse matrices and for
        `MCDEOperator`). Each chain is mathematically identical to `_lanczosChain` with the same arguments: it stops
        at breakdown (residual < tol), at maxiter, or when its spectrum has converged (`check`, see
        `_lanczosChain`); its coefficients are then frozen while the others continue.

        Returns:
            list of (a, b, converged) per chain; converged is False if the chain reached maxiter while a
            convergence check was requested
        """
        M, p = S0.shape
        if reorthogonalize:
            maxiter = min(maxiter, M)
        a = np.zeros((maxiter, p))
        b = np.zeros((maxiter, p))
        V = np.empty((p, maxiter, M)) if reorthogonalize else None
        v = np.array(S0, dtype=np.float64)
        v_prev = np.zeros((M, p))
        beta = np.zeros(p)
        nsteps = np.zeros(p, dtype=int)
        active = np.ones(p, dtype=bool)
        A_prev = [None] * p
        n_ok = np.zeros(p, dtype=int)
        for k in range(maxiter):
            if reorthogonalize:
                V[:, k, :] = v.T
            W = np.asarray(H @ v)
            ak = np.einsum("mi,mi->i", v, W)
            a[k, active] = ak[active]
            nsteps[active] = k + 1
            n = k + 1
            if n == maxiter:
                break
            if check is not None and n % check[3] == 0:
                for i in np.flatnonzero(active):
                    A_now = MCDE.AA_Lanczos(check[0], check[1], a[:n, i], b[:n, i])[:, 1]
                    if A_prev[i] is not None and np.abs(A_now - A_prev[i]).max() <= check[2] * A_now.max():
                        n_ok[i] += 1
                        if n_ok[i] >= 2:
                            active[i] = False
                    else:
                        n_ok[i] = 0
                    A_prev[i] = A_now
                if not active.any():
                    break
            W -= ak * v
            if k:
                W -= beta * v_prev
            if reorthogonalize:
                for i in np.flatnonzero(active):
                    Vi = V[i, :n]                                  # contiguous (n, M)
                    wi = np.ascontiguousarray(W[:, i])
                    for _ in range(2):
                        wi -= (Vi @ wi) @ Vi
                    W[:, i] = wi
            bk = np.linalg.norm(W, axis=0)
            stop = active & (bk < tol)
            active &= ~stop
            if not active.any():
                break
            beta = np.where(active, bk, 0.0)
            b[k + 1, active] = bk[active]
            v_prev = v
            v = np.where(active, W / np.where(bk > 0, bk, 1.0), 0.0)
        unconverged = active if check is not None else np.zeros(p, dtype=bool)
        return [(a[:nsteps[i], i].copy(), b[:nsteps[i], i].copy(), not unconverged[i]) for i in range(p)]

    @staticmethod
    def connectedComponents(matrix, indices):
        """
        Groups the states `indices` by the connected components of the sparsity graph of `matrix`.
        States in different components are not coupled by the Hamiltonian at any order, so G_ij = 0 between them
        and each component can be treated separately.

        Returns:
            list of (states, members): `states` are all basis states of a component that contains at least one of
            `indices` (sorted array), `members` are the entries of `indices` in that component.
        """
        m = sp_sparse.csr_matrix(matrix)
        graph = sp_sparse.csr_matrix((np.asarray(m.data != 0, dtype=np.int8), m.indices, m.indptr), shape=m.shape)
        graph.eliminate_zeros()
        _, labels = sp_csgraph.connected_components(graph, directed=False)
        groups = defaultdict(list)
        for i in indices:
            groups[labels[i]].append(int(i))
        return [(np.flatnonzero(labels == c), members) for c, members in groups.items()]

    def LanczosBlock(self, matrix, starts, maxdim=None, returnLanczosVectors=False, deflationTol=1e-10):
        """
        Block Haydock-Lanczos algorithm from the unit vectors $|i\\rangle$, i in `starts` (one-particle states).
        It transforms `matrix` into a block tridiagonal matrix with diagonal blocks $A_k$ and off-diagonal blocks
        $B_k$ such that the first block of its resolvent is $G_{ij}(z)$ for all i, j in `starts`.
        Blocks shrink (deflation) when the new block vectors are linearly dependent; the recursion stops when the
        residual block vanishes (norm < `self.lanczos_tol`, invariant subspace found) or when `maxdim` Lanczos
        vectors have been generated. Full reorthogonalization (classical Gram-Schmidt applied twice).

        Parameters:
            matrix  : effective Hamiltonian, `scipy.sparse` matrix or numpy array (shape: (M,M))
            starts  : indices of the start states (sequence of int)
            maxdim  : maximum number of Lanczos vectors; default M (int)
            returnLanczosVectors : also return the Lanczos vectors as rows (bool)
            deflationTol : a new block vector is dropped when its singular value is below
                          max(self.lanczos_tol, deflationTol * ||H||), with ||H|| estimated from the blocks so far.
                          A purely absolute threshold would keep rounding noise as new directions when the
                          Krylov space closes (e.g. for atoms, whose symmetry makes it small). (float)

        Returns:
            Ablocks : list of symmetric diagonal blocks, A_k of shape (p_k, p_k)
            Bblocks : list of off-diagonal blocks, B_k of shape (p_k, p_{k-1}); B_0 is an empty (p_0, 0) array
            lv (optional) : Lanczos vectors as rows, shape (sum_k p_k, M)
        """
        H = MCDE._asFloat64(matrix)
        M = H.shape[0]
        starts = [int(i) for i in starts]
        p = len(starts)
        maxdim = M if maxdim is None else min(int(maxdim), M)
        tol = self.lanczos_tol
        V = np.empty((maxdim, M))
        Q = np.zeros((M, p))
        Q[starts, np.arange(p)] = 1.0
        Ablocks, Bblocks = [], [np.zeros((p, 0))]
        n = 0
        Q_prev, B = None, None
        hnorm = 0.0
        while True:
            pk = Q.shape[1]
            V[n:n + pk] = Q.T
            n += pk
            W = np.asarray(H @ Q)
            A = Q.T @ W
            A = 0.5 * (A + A.T)
            Ablocks.append(A)
            hnorm = max(hnorm, np.abs(A).max())
            if n >= maxdim:
                break
            W -= Q @ A
            if Q_prev is not None:
                W -= Q_prev @ B.T
            for _ in range(2):
                W -= V[:n].T @ (V[:n] @ W)
            U, S, Vh = np.linalg.svd(W, full_matrices=False)
            hnorm = max(hnorm, S[0] if S.size else 0.0)
            keep = S > max(tol, deflationTol * hnorm)
            if not keep.any():
                break
            keep_n = min(int(keep.sum()), maxdim - n)
            Q_prev, Q = Q, np.ascontiguousarray(U[:, :keep_n])
            B = S[:keep_n, None] * Vh[:keep_n]          # (p_{k+1}, p_k)
            Bblocks.append(B)
        if len(Bblocks) > len(Ablocks):
            Bblocks = Bblocks[:len(Ablocks)]
        if returnLanczosVectors:
            return Ablocks, Bblocks, V[:n]
        return Ablocks, Bblocks

    @staticmethod
    def blockRitz(Ablocks, Bblocks):
        """
        Eigenvalues (Ritz values) theta and eigenvectors U of the block tridiagonal Lanczos matrix T.
        With the Lanczos vectors lv (rows), lv.T @ U are the corresponding (Ritz) eigenvectors of the effective
        Hamiltonian, Eq. (14) of the MCDE paper; when the Krylov space is exhausted they are exact eigenvectors.
        """
        return scipy.linalg.eigh(MCDE.blockTridiagonal(Ablocks, Bblocks))

    @staticmethod
    def AA_BlockLanczos(omega_array, eta, Ablocks, Bblocks, ritz=None):
        """
        Diagonal spectral functions from a block Lanczos recursion. They equal the matrix continued fraction

        \\[
        G(z) = \\left[z - A_0 - B_1^T \\left[z - A_1 - B_2^T [z - A_2 - \\cdots]^{-1} B_2\\right]^{-1} B_1\\right]^{-1},
        \\qquad A_{ii}(\\omega) = -\\frac{1}{\\pi}\\mathrm{Im}\\,G_{ii}(\\omega+i\\eta),
        \\]

        (for block size 1 the scalar continued fraction of Eq. (13)), and are evaluated through the eigenvalues
        $\\theta_\\lambda$ and eigenvectors $U$ of the block tridiagonal matrix T:
        $A_{ii}(\\omega)=\\sum_\\lambda |U_{i\\lambda}|^2 \\frac{\\eta/\\pi}{(\\omega-\\theta_\\lambda)^2+\\eta^2}$.

        Parameters:
            omega_array : energies (shape: (K,))
            eta : Lorentzian broadening (float)
            Ablocks, Bblocks : output of `LanczosBlock`
            ritz : optional (theta, U) from `blockRitz`, to avoid diagonalizing T again

        Returns:
            A_diag : array of shape (K, p_0); column j is A_ii(omega) of the j-th start state
        """
        omega_array = np.asarray(omega_array, dtype=float)
        p0 = Ablocks[0].shape[0]
        theta, U = MCDE.blockRitz(Ablocks, Bblocks) if ritz is None else ritz
        Wt = U[:p0] ** 2                                   # (p0, n_eig)
        out = np.empty((omega_array.size, p0))
        step = max(1, int(2e7 // max(1, theta.size)))
        for c in range(0, omega_array.size, step):
            w = omega_array[c:c + step]
            L = (eta / np.pi) / ((w[None, :] - theta[:, None]) ** 2 + eta ** 2)
            out[c:c + step] = (Wt @ L).T
        return out

    @staticmethod
    def blockTridiagonal(Ablocks, Bblocks):
        """
        Assembles the (block) tridiagonal Lanczos matrix T from `LanczosBlock` output. With the Lanczos vectors
        `lv` (rows), approximate eigenvectors of the effective Hamiltonian are lv.T @ t for eigenvectors t of T,
        as in Eq. (14) of the MCDE paper; they can be used for peak assignment.
        """
        sizes = [A.shape[0] for A in Ablocks]
        off = np.concatenate(([0], np.cumsum(sizes)))
        T = np.zeros((off[-1], off[-1]))
        for k, A in enumerate(Ablocks):
            T[off[k]:off[k + 1], off[k]:off[k + 1]] = A
            if k:
                B = Bblocks[k]
                T[off[k]:off[k + 1], off[k - 1]:off[k]] = B
                T[off[k - 1]:off[k], off[k]:off[k + 1]] = B.T
        return T

    def spectralFunction(self,omega_array,eta,matrixFree=True,secondBorn=False,returnEigenvectors=False,returnHamiltonian=False,**kwargs):
        """
        One-particle spectral function $A(\\omega)=\\sum_i A_{ii}(\\omega)$ (Eqs. (11) and (13)) of the spin-adapted
        effective Hamiltonian, and optionally the eigenvectors for peak assignment: the default way to compute a
        spectrum.

        By default the Hamiltonian is not built. The matrix-free operator (`spinAdaptedMCDEOperator`) supplies the
        products H @ x; it is split into independent symmetry blocks (`MCDEOperator.couplingBlocks`), and each block
        is treated by block Lanczos started from all its one-particle states (`LanczosSpectrum`, method "auto": block
        Lanczos for blocks up to `blockMaxDim`=20000, chains above). With `returnEigenvectors=True` the eigenvalues
        and eigenvectors follow from the Lanczos vectors (Eq. (14)); when the Krylov space is exhausted (default) they
        are the exact eigenvectors of all states that couple to a one-particle state, in the format of
        `getTopContributionsInEvec(eigen, evecs, ...)`, labelled by `self.nspace_spatials_MCDE`.
        With `matrixFree=False` the stored sparse matrix is used instead (`spinAdaptedMCDESparse`, or
        `spinAdaptedMCDESparseOrig` for second Born). The three-particle space is `self.nspace` (default:
        `g03spaceSelection()`).

        Parameters:
            omega_array : energies (shape: (K,))
            eta         : Lorentzian broadening (float)
            matrixFree  : matrix-free operator (True, default) or stored matrix (False) (bool)
            secondBorn  : second-Born instead of MCDE effective Hamiltonian (bool)
            returnEigenvectors : also return eigenvalues and eigenvectors (block Lanczos) (bool)
            returnHamiltonian : also return the operator or matrix that was used (bool)
            **kwargs    : passed to `LanczosSpectrum`, e.g. returnDiagonal, ritzMinWeight (keep only eigenvectors
                          with at least this one-particle weight, to save memory), ritzWindow, method, maxdim,
                          detectSymmetry, blockMaxDim.

        Returns:
            A(omega_array) : array (omega, A) of shape (K, 2)
            diagonal (if returnDiagonal) : dict {i: A_ii(omega_array)}
            eigen, evecs (if returnEigenvectors) : eigenvalues (L,) and eigenvectors (M, L) as columns
            H (if returnHamiltonian) : the operator or matrix
        """
        if getattr(self, "nspace", None) is None:
            self.nspace = self.g03spaceSelection()
        if matrixFree:
            H = self.spinAdaptedMCDEOperator(secondBorn=secondBorn)
        elif secondBorn:
            # spinAdaptedMCDESparse ignores secondBorn; spinAdaptedMCDESparseOrig builds the second-Born matrix
            mcde_flag = self.mcde
            self.mcde = False
            try:
                H = self.spinAdaptedMCDESparseOrig(True)
            finally:
                self.mcde = mcde_flag
        else:
            H = self.spinAdaptedMCDESparse(False)
        if returnEigenvectors:
            kwargs.setdefault("method", "block")
        result = self.LanczosSpectrum(H, self.nBas, omega_array, eta, returnEigenvectors=returnEigenvectors, **kwargs)
        if returnHamiltonian:
            return (result if isinstance(result, tuple) else (result,)) + (H,)
        return result

    def LanczosSpectrum(self,matrix,nbas,omega_array,eta,indices=None,weights=None,method="auto",convergenceTol=1e-8,checkEvery=100,orthogonalize=True,maxdim=None,blockMaxDim=20000,batchSize=None,memoryLimit=4e9,returnDiagonal=False,returnEigenvectors=False,ritzMinWeight=0.0,ritzWindow=None,detectSymmetry=True):
        """
        One-particle spectral function, Eq. (11) with each diagonal element from Eq. (13):

        \\[
        A(\\omega)=\\sum_{i} w_i\\, A_{ii}(\\omega),\\qquad A_{ii}(\\omega) = -\\frac{1}{\\pi}\\mathrm{Im}\\,G_{ii}(\\omega+i\\eta).
        \\]

        The states are first grouped by the connected components of the sparsity graph of `matrix` (states in
        different components are never coupled), and every component is treated with its own, smaller matrix.
        Basis states that cannot be reached from any of the start states are dropped.

        method="auto" (default): "block" for coupled blocks of dimension <= `blockMaxDim`, "chains" for larger ones
            and for a matrix-free operator (which has no sparsity pattern to split the space into blocks).
        method="chains": one scalar Lanczos chain per start state |i>, evaluated with Eq. (13)
            (`AA_Lanczos`). A chain stops after `self.iterations` steps, when its residual drops below
            `self.lanczos_tol`, or - usually much earlier - when its spectrum on `omega_array` has converged to
            `convergenceTol` (checked every `checkEvery` steps). `orthogonalize=False` (no reorthogonalization)
            needs only O(M) memory per chain and is several times faster per step, but may need more steps.
        method="block": one block Lanczos recursion per component, started from all its one-particle states at once
            (`LanczosBlock`), run until the Krylov space is exhausted or `maxdim` vectors. Also gives the full
            G_ij and approximate eigenvectors (see `blockTridiagonal`); memory O(K M) for K Lanczos vectors.
        With converged recursions both give the same result as `AA_vectorized` from exact diagonalization.

        Parameters:
            matrix      : effective Hamiltonian, numpy array or `scipy.sparse` matrix (shape: (M,M))
            nbas        : number of one-particle basis states (int)
            omega_array : energies at which the spectrum is evaluated (shape: (K,))
            eta         : Lorentzian broadening (float)
            indices     : one-particle states i to include; default range(nbas) (sequence of int)
            weights     : weight w_i of each state, default 1. With method="chains" one can pass one representative per
                          set of symmetry-equivalent orbitals and its multiplicity (sequence of float)
            method      : "auto", "chains" or "block" (str)
            blockMaxDim : auto: largest component dimension treated with the block method; its Lanczos vectors
                          need about 8*dim**2 bytes (int)
            convergenceTol : chains: stop when two consecutive checks change A_ii by less than convergenceTol*max(A_ii)
                          on omega_array; None disables the check (float)
            checkEvery  : chains: steps between convergence checks (int)
            orthogonalize : chains: full reorthogonalization (True) or none (False) (bool)
            maxdim      : block: maximum number of Lanczos vectors per component, default: all (int)
            batchSize   : chains: number of chains run in lockstep (one matrix-block product per step). Default: as
                          many as fit in `memoryLimit` bytes of Lanczos vectors (all, without reorthogonalization) (int)
            memoryLimit : chains: memory budget in bytes for the stored Lanczos vectors of a batch (float)
            returnDiagonal : also return a dict {i: A_ii(omega)} (bool)
            returnEigenvectors : block method only: also return eigenvalues and eigenvectors of the effective
                          Hamiltonian obtained from the Lanczos vectors (Eq. (14)), in the full basis and in the format
                          of `getTopContributionsInEvec(eigen, evecs, ...)` (eigenvectors as columns, sorted by energy).
                          When the Krylov space is exhausted (the default, maxdim=None) they are the exact eigenvectors
                          of every state that couples to a one-particle state. (bool)
            ritzMinWeight : keep only eigenvectors with one-particle weight sum_i |c_i|^2 >= ritzMinWeight
                          (states with smaller weight do not show up in the spectrum) (float)
            ritzWindow  : keep only eigenvalues in this (emin, emax) range (tuple or None)
            detectSymmetry : for the matrix-free `MCDEOperator`: split it into independent symmetry blocks
                          (`MCDEOperator.couplingBlocks`) and treat each block separately. A stored matrix is always
                          split by its sparsity pattern. (bool)

        Returns:
            A(omega_array) : array (omega, A) of shape (K, 2)
            diagonal (optional) : dict {i: A_ii(omega_array)}
            eigen, evecs (optional) : eigenvalues (L,) and eigenvectors (M, L) as columns
        """
        indices = list(range(nbas)) if indices is None else [int(i) for i in indices]
        weights = np.ones(len(indices)) if weights is None else np.asarray(weights, dtype=float)
        if len(weights) != len(indices):
            raise ValueError("indices and weights must have the same length")
        w_of = dict(zip(indices, weights))
        omega_array = np.asarray(omega_array, dtype=float)
        total = np.zeros(omega_array.shape)
        diagonal = {}
        eig_parts, vec_parts = [], []
        H = MCDE._asFloat64(matrix)
        if isinstance(H, MCDEOperator) and detectSymmetry:
            components = [(st, [i for i in indices if i in set(orb.tolist())]) for st, orb in H.couplingBlocks()]
            components = [(st, mem) for st, mem in components if mem]
        elif isinstance(H, sp_linalg.LinearOperator):
            components = [(np.arange(H.shape[0]), indices)]      # no stored sparsity pattern to split
        else:
            components = MCDE.connectedComponents(H, indices)
        self.verbose2(f"{len(components)} coupled block(s) of sizes {[len(s) for s, _ in components]} "
                      f"(full matrix: {H.shape[0]})")
        for states, members in components:
            if len(states) == H.shape[0]:
                Hc = H
            elif isinstance(H, MCDEOperator):
                Hc = H.restrict(states)
            else:
                Hc = H[states][:, states]
            local = np.searchsorted(states, members)
            is_op = isinstance(Hc, sp_linalg.LinearOperator)
            use = method if method != "auto" else ("block" if len(states) <= blockMaxDim or returnEigenvectors
                                                   else "chains")
            if returnEigenvectors and use != "block":
                raise ValueError("returnEigenvectors needs method='block' (chains keep no Lanczos vectors)")
            if use == "block":
                if returnEigenvectors:
                    Ab, Bb, lv = self.LanczosBlock(Hc, local, maxdim=maxdim, returnLanczosVectors=True)
                else:
                    Ab, Bb = self.LanczosBlock(Hc, local, maxdim=maxdim)
                self.verbose2(f"block Lanczos: {len(members)} start states, {sum(a.shape[0] for a in Ab)} Lanczos "
                              f"vectors in {len(Ab)} blocks (component dimension {len(states)})")
                theta, U = MCDE.blockRitz(Ab, Bb)
                Aii = MCDE.AA_BlockLanczos(omega_array, eta, Ab, Bb, ritz=(theta, U))
                for col, i in enumerate(members):
                    diagonal[i] = Aii[:, col]
                if returnEigenvectors:
                    p0 = Ab[0].shape[0]
                    keep = (U[:p0] ** 2).sum(0) >= ritzMinWeight
                    if ritzWindow is not None:
                        keep &= (theta >= ritzWindow[0]) & (theta <= ritzWindow[1])
                    vec = lv.T @ U[:, keep]                          # (component dimension, L)
                    full = np.zeros((H.shape[0], vec.shape[1]))
                    full[states] = vec
                    eig_parts.append(theta[keep])
                    vec_parts.append(full)
                    del lv, vec
            elif use == "chains":
                check = None if convergenceTol is None else (omega_array, eta, convergenceTol, int(checkEvery))
                Mc = len(states)
                if batchSize is not None:
                    bs = int(batchSize)
                elif orthogonalize:
                    bs = int(memoryLimit // (8.0 * Mc * min(self.iterations, Mc)))
                else:
                    bs = len(members)
                bs = max(1, min(bs, len(members)))
                for c0 in range(0, len(members), bs):
                    S0 = np.zeros((Mc, len(members[c0:c0 + bs])))
                    S0[local[c0:c0 + bs], np.arange(S0.shape[1])] = 1.0
                    res = MCDE._lanczosChainsBatched(Hc, S0, self.iterations, self.lanczos_tol,
                                                     reorthogonalize=orthogonalize, check=check)
                    for i, (a, b, conv) in zip(members[c0:c0 + bs], res):
                        self.verbose3(f"chain for state {i}: {len(a)} steps")
                        if not conv:
                            warnings.warn(f"Lanczos chain for state {i} reached self.iterations = {self.iterations} "
                                          f"before its spectrum converged to {convergenceTol}; increase self.iterations.")
                        diagonal[i] = MCDE.AA_Lanczos(omega_array, eta, a, b)[:, 1]
            else:
                raise ValueError("method must be 'auto', 'block' or 'chains'")
            for i in members:
                total += w_of[i] * diagonal[i]
        self.timed("Lanczos spectrum", 2)
        result = np.column_stack((omega_array, total))
        out = (result,)
        if returnDiagonal:
            out += (diagonal,)
        if returnEigenvectors:
            eigen = np.concatenate(eig_parts) if eig_parts else np.zeros(0)
            order = np.argsort(eigen, kind="stable")
            evecs = np.concatenate(vec_parts, axis=1)[:, order] if vec_parts else np.zeros((H.shape[0], 0))
            out += (eigen[order], evecs)
        return out[0] if len(out) == 1 else out

    def LanczosAlgorithm(self,matrix,nbas,start=None):
        """
        Compute the Haydock-Lanczos algorithm for an effective Hamiltonian `matrix` up to `self.iterations`.
        The Lanczos algorithm starts from the vector $\psi_0$ selected by `start` (see `lanczosStartVector`); it has zero
        three-particle coefficients. The resulting continued fraction is the single diagonal element
        $\langle\psi_0|G(z)|\psi_0\rangle$. For the one-particle spectral function $A=\sum_i A_{ii}$ use `LanczosSpectrum`,
        which runs one chain per start vector $|i\rangle$. $\psi_0$ is multiplied with the effective Hamiltonian $H$ (`matrix`) to generate an approximate vector $\psi_1$.
        From $\psi_0$ and $\psi_1$ Lanczos coefficients $a,b$ are won. Then, the algorithm is repeated iteratively,
        with $\psi_{i+1}=H\psi_{i}$, until either `self.iterations` iterations are done, or the norm of $\psi_{i+1}$ is smaller
        than `self.lanczos_tol`, in which case an invariant subspace of $H$ has been probed.
        For each iteration step, a full Gram-Schmidt reorthogonalization of the Lanczos vectors $\psi_0,...,\psi_{i+1}$ is performed
 
        Parameters:
            matrix : effective Hamiltonian as a numpy array (shape: (M,M))
            nbas       : number of one-particle basis states. For the full effective Hamiltonian it is twice the number of restricted Hartree-Fock spatial orbitals. For the spin-adapted
            Hamiltonian it is the number of restricted Hartree-Fock spatial orbitals. (int)
            start : start vector. An int i gives the unit vector |i> (one-particle state i, yields A_ii);
            an array of length `nbas` or M gives that (normalized) vector; None gives the legacy uniform vector
            over all one-particle states, which yields N^-1 sum_ij G_ij and NOT the spectral function. (int, array or None)

        Returns:
            a       : array of diagonal terms [a1, a2, ..., an] of the Lanczos tridiagonal matrix (length n)
            b       : array of off-diagonal terms [b1, b2, ..., bn] of the Lanczos tridiagonal matrix. (length n)
        """
        self.verbose1("Starting Lanczos Algorithm")
        
        acoeff = np.zeros(self.iterations)
        bcoeff = np.zeros(self.iterations)  # will ignore bcoeff[0]
        lanczosBasis = np.zeros((self.iterations, len(matrix)))
        
        # Start vector
        s0 = self.lanczosStartVector(len(matrix), nbas, start)
        lanczosBasis[0] = s0
        
        # First step
        w = matrix @ s0
        acoeff[0] = np.dot(s0, w)
        w -= acoeff[0] * s0
        bcoeff[1] = np.linalg.norm(w)
        if bcoeff[1] < self.lanczos_tol:
            # s0 is an eigenvector of the matrix (e.g. an uncoupled orbital): A_ii is a single pole at a0
            self.verbose2("Breakdown at step 0")
            return self._lanczosEarlyReturn(acoeff, bcoeff, lanczosBasis, locals().get('returnLanczosVectors', False))
        lanczosBasis[1] = w / bcoeff[1]
        
        # Main loop
        for i in range(1, self.iterations - 1):
            v_prev = lanczosBasis[i - 1]
            v_curr = lanczosBasis[i]
            w = matrix @ v_curr
            acoeff[i] = np.dot(v_curr, w)
            w -= acoeff[i] * v_curr + bcoeff[i] * v_prev
        
            # Optional: reorthogonalize w to all previous basis vectors
            # for j in range(i):
            #     w -= np.dot(lanczosBasis[j], w) * lanczosBasis[j]
        
            # FULL REORTHOGONALIZATION
            for j in range(i + 1):
                w -= np.dot(lanczosBasis[j], w) * lanczosBasis[j]
        
            bcoeff[i + 1] = np.linalg.norm(w)
            if bcoeff[i + 1] < self.lanczos_tol:
                self.verbose2("Breakdown at step "+ str(i))
                break
            lanczosBasis[i + 1] = w / bcoeff[i + 1]
        
        acoeff[self.iterations - 1] = lanczosBasis[self.iterations - 1] @ matrix @ lanczosBasis[self.iterations - 1].T
        
        self.timed("Lanczos Algorithm", 2)
        
        return acoeff,bcoeff
    
    def LanczosAlgorithmSparse0(self,matrix,nbas,start=None):
        """
        Compute the Haydock-Lanczos algorithm for a sparse effective Hamiltonian `matrix` up to `self.iterations`.
        The Lanczos algorithm starts from the vector $\psi_0$ selected by `start` (see `lanczosStartVector`); it has zero
        three-particle coefficients. The resulting continued fraction is the single diagonal element
        $\langle\psi_0|G(z)|\psi_0\rangle$. For the one-particle spectral function $A=\sum_i A_{ii}$ use `LanczosSpectrum`,
        which runs one chain per start vector $|i\rangle$. $\psi_0$ is multiplied with the effective Hamiltonian $H$ (`matrix`) to generate an approximate vector $\psi_1$.
        From $\psi_0$ and $\psi_1$ Lanczos coefficients $a,b$ are won. Then, the algorithm is repeated iteratively,
        with $\psi_{i+1}=H\psi_{i}$, until either `self.iterations` iterations are done, or the norm of $\psi_{i+1}$ is smaller
        than `self.lanczos_tol`, in which case an invariant subspace of $H$ has been probed.
        For each iteration step, a full Gram-Schmidt reorthogonalization of the Lanczos vectors $\psi_0,...,\psi_{i+1}$ is performed
 
        Parameters:
            matrix : effective Hamiltonian as a `scipy.sparse` csr matrix (shape: (M,M))
            nbas       : number of one-particle basis states. For the full effective Hamiltonian it is twice the number of restricted Hartree-Fock spatial orbitals. For the spin-adapted
            Hamiltonian it is the number of restricted Hartree-Fock spatial orbitals. (int)
            start : start vector. An int i gives the unit vector |i> (one-particle state i, yields A_ii);
            an array of length `nbas` or M gives that (normalized) vector; None gives the legacy uniform vector
            over all one-particle states, which yields N^-1 sum_ij G_ij and NOT the spectral function. (int, array or None)

        Returns:
            a       : array of diagonal terms [a1, a2, ..., an] of the Lanczos tridiagonal matrix (length n)
            b       : array of off-diagonal terms [b1, b2, ..., bn] of the Lanczos tridiagonal matrix. (length n)
        """
        self.verbose1("Starting Lanczos Algorithm")
        
        matrix_length=matrix.shape[0]
        
        acoeff = np.zeros(self.iterations)
        bcoeff = np.zeros(self.iterations)  # will ignore bcoeff[0]
        lanczosBasis = np.zeros((self.iterations, matrix_length))
        
        # Start vector
        s0 = self.lanczosStartVector(matrix_length, nbas, start)
        lanczosBasis[0] = s0
        
        # First step
        w = matrix @ s0
        acoeff[0] = np.dot(s0, w)
        w -= acoeff[0] * s0
        bcoeff[1] = np.linalg.norm(w)
        if bcoeff[1] < self.lanczos_tol:
            # s0 is an eigenvector of the matrix (e.g. an uncoupled orbital): A_ii is a single pole at a0
            self.verbose2("Breakdown at step 0")
            return self._lanczosEarlyReturn(acoeff, bcoeff, lanczosBasis, locals().get('returnLanczosVectors', False))
        lanczosBasis[1] = w / bcoeff[1]
        
        # Main loop
        for i in range(1, self.iterations - 1):
            v_prev = lanczosBasis[i - 1]
            v_curr = lanczosBasis[i]
            w = matrix @ v_curr
            acoeff[i] = np.dot(v_curr, w)
            w -= acoeff[i] * v_curr + bcoeff[i] * v_prev
        
            # Optional: reorthogonalize w to all previous basis vectors
            # for j in range(i):
            #     w -= np.dot(lanczosBasis[j], w) * lanczosBasis[j]
        
            # FULL REORTHOGONALIZATION
            for j in range(i + 1):
                w -= np.dot(lanczosBasis[j], w) * lanczosBasis[j]
        
            bcoeff[i + 1] = np.linalg.norm(w)
            if bcoeff[i + 1] < self.lanczos_tol:
                self.verbose2("Breakdown at step "+ str(i))
                break
            lanczosBasis[i + 1] = w / bcoeff[i + 1]
        
        self.w=lanczosBasis
        
        acoeff[self.iterations - 1] = lanczosBasis[self.iterations - 1] @ matrix @ lanczosBasis[self.iterations - 1].T
        
        self.timed("Lanczos Algorithm", 2)
        
        return acoeff,bcoeff
    
    
    
    def LanczosAlgorithmSparse(self,matrix,nbas,returnLanczosVectors=False,start=None):
        """
        Compute the Haydock-Lanczos algorithm for a sparse effective Hamiltonian `matrix` up to `self.iterations`.
        The chain starts from the vector $\\psi_0$ selected by `start` (see `lanczosStartVector`); it has zero
        three-particle coefficients. The resulting continued fraction is the single diagonal element
        $\\langle\\psi_0|G(z)|\\psi_0\\rangle$. For the one-particle spectral function $A=\\sum_i A_{ii}$ use `LanczosSpectrum`.
        The chain stops after `self.iterations` steps or when the norm of the Lanczos residual is smaller than
        `self.lanczos_tol` (an invariant subspace has been found). Full reorthogonalization (classical Gram-Schmidt, applied twice).

        Parameters:
            matrix : effective Hamiltonian as a `scipy.sparse` matrix or numpy array (shape: (M,M))
            nbas       : number of one-particle basis states. For the full effective Hamiltonian it is twice the number of restricted Hartree-Fock spatial orbitals. For the spin-adapted
            Hamiltonian it is the number of restricted Hartree-Fock spatial orbitals. (int)
            returnLanczosVectors : True if you want to return the Lanczos vectors of the Krylov Basis. (Bool)
            start : start vector. An int i gives the unit vector |i> (one-particle state i, yields A_ii);
            an array of length `nbas` or M gives that (normalized) vector; None gives the legacy uniform vector
            over all one-particle states, which yields N^-1 sum_ij G_ij and NOT the spectral function. (int, array or None)

        Returns:
            a       : array of diagonal terms [a0, a1, ..., an] of the Lanczos tridiagonal matrix (length n)
            b       : array of off-diagonal terms [b0, b1, ..., bn] of the Lanczos tridiagonal matrix, b0 = 0 is unused (length n)
            lv (optional) : if returnLanczosVectors is True, returns an array of row Lanczos vectors (shape (n,M))
        """
        self.verbose1("Starting Lanczos Algorithm")
        H = MCDE._asFloat64(matrix)
        s0 = self.lanczosStartVector(H.shape[0], nbas, start)
        a, b, V = MCDE._lanczosChain(H, s0, self.iterations, self.lanczos_tol, reorthogonalize=True, store=True)
        if len(a) < self.iterations:
            self.verbose2("Breakdown at step " + str(len(a) - 1))
        self.w = V
        self.timed("Lanczos Algorithm", 2)
        if returnLanczosVectors:
            return a, b, V
        return a, b

    def LanczosAlgorithmSparseNoOrth(self,matrix,nbas,returnLanczosVectors=False,start=None):
        """
        Haydock-Lanczos chain as `LanczosAlgorithmSparse`, but without reorthogonalization (memory O(M) unless the
        Lanczos vectors are requested). In finite precision the Lanczos vectors lose orthogonality, which produces
        spurious copies of converged poles; the continued fraction is nevertheless usually accurate for broadened spectra.
        Check against `LanczosAlgorithmSparse` before relying on it.

        Parameters:
            matrix, nbas, returnLanczosVectors, start : as in `LanczosAlgorithmSparse`

        Returns:
            a, b (, lv) : as in `LanczosAlgorithmSparse`
        """
        self.verbose1("Starting Lanczos Algorithm (no reorthogonalization)")
        H = MCDE._asFloat64(matrix)
        s0 = self.lanczosStartVector(H.shape[0], nbas, start)
        a, b, V = MCDE._lanczosChain(H, s0, self.iterations, self.lanczos_tol, reorthogonalize=False,
                                     store=returnLanczosVectors)
        if V is not None:
            self.w = V
        self.timed("Lanczos Algorithm", 2)
        if returnLanczosVectors:
            return a, b, V
        return a, b

#%% plotting
    @staticmethod
    def AA_vectorized(omega_array, eta, eig31, evec31, nBas):
        """
        Generates the spectrum $A(\omega)$ for the one-particle space.
        The spectrum is evaluated over the three-particle space according to
        
        
        \[
        A^{\\text{1p}}(\\omega)=\\frac{1}{\\pi}\\sum_{i} |\\text{Im} G^{\\text{1p}}_{3,(i;i)}(\\omega)|,
        \]
        
        with 
        
        \[
        G^{\\text{1p}}_{3,(i;m)}(\\omega) =  \\sum_{\\lambda}\\frac{A^{i}_{\\lambda}A^{*m}_{\\lambda}}{\\omega-E_{\\lambda}}.
        \]
        
        The $A^{i}_{\lambda},A^{*m}_{\lambda}$ are the one-particle part of the effective Hamiltonian's $\lambda$th eigenvectors. $\omega_{\lambda}$
        is the $\lambda$th eigenenergy.
 
        Parameters:
            omega_array : array of float energies over which the spectrum is calculated (shape: (M,))
            eta : Lorentzian broadening (float)
            eig31       : eigenenergies of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$))
            evec31       : row-eigenvectors of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$,$\lambda$))
            nBas       : number of one-particle basis states. For the full effective Hamiltonian it is twice the number of restricted Hartree-Fock spatial orbitals. For the spin-adapted
            Hamiltonian it is the number of restricted Hartree-Fock spatial orbitals. (int)

        Returns:
            A(omega_array) : array of real values representing the one-particle spectrum over the energy range omega_array  (shape: (M,))
        """
        print("Calculating the spectrum")
        start_time=time.time()
        evec_squared = evec31[:nBas, :] * evec31[:nBas, :].conj()  # shape (nBas, nEig)
        
        denom = eig31[:, np.newaxis].real  # shape (nEig, 1)
    
        omega_eta = omega_array[np.newaxis, :] - denom + 1j*eta # shape (nEig, N_omega)
    
        weights = np.sum(evec_squared, axis=0)  # shape (nEig,)
    
        
        response = np.sum(weights[:, np.newaxis] / omega_eta, axis=0)  # shape (N_omega,)
        
        amplitudes=-1 / np.pi * np.imag(response)
        result = np.column_stack((omega_array.flatten(), amplitudes))
        end_time=time.time()
        elapsed=end_time-start_time
        print(f"Calculating spectrum took {elapsed:.2f} seconds")
        return result
    
    @staticmethod
    def AA_Lanczos(omega_array,eta, a, b):
        """
        Generates the spectrum $A(\omega)$ for the one-particle space for Lanczos parameters.
        Evaluation of the continued fraction of the Lanczos tridiagonal matrix elements over an energy range omega_array.
        Returns a spectrum $A(z)$ as an array.
        $z$ represents $\omega +i\eta$, with $\eta$ the Lorentzian broadening, and $\omega$ the energies.
        The spectrum formula used is:
            
        \[
        A(z) = -\\frac{1}{\\pi} \\mathrm{Im}[ z - a_0 - \\cfrac{b_1^2}{z - a_1 - \\cfrac{b_2^2}{z - a_2 - \\cdots}} ]^{-1}
        \]
        
        Parameters:
            omega_array : array of float energies over which the spectrum is calculated (shape: (M,))
            eta : Lorentzian broadening (float)
            a       : array of diagonal terms [a1, a2, ..., an] of the Lanczos tridiagonal matrix (length n)
            b       : array of off-diagonal terms [b1, b2, ..., bn] of the Lanczos tridiagonal matrix. The first term b1 
            is automatically discarded (length n)

        Returns:
            A(omega_array) : array of real values representing the spectrum over the energy range omega_array  (shape: (M,))
        """
        b=b[1:]
        z_array=omega_array + 1j*eta
        z_array = np.asarray(z_array)
        result = z_array - a[-1]

        for i in reversed(range(len(b))):
            result = z_array - a[i] - b[i]**2 / result
        result = np.column_stack((z_array.real, -(1/result).imag/np.pi))
        return result
    
    @staticmethod
    def AA_vectorized_3p(omega_array, eta, eig31, evec31, nBas):
        """
        Generates the spectrum $A(\omega)$ for the three-particle space.
        The spectrum is evaluated over the three-particle space according to
        
        \[
        A^{\\text{3p}}(\\omega)=\\frac{1}{\\pi}\sum_{ijk} |\\text{Im} G^{\\text{3p}}_{3,(ijk;ijk)}(\\omega)|,
        \]
        
        with 
        
        \[
        G^{\\text{3p}}_{3,(ijl;mok)}(\\omega) =  \\sum_{\\lambda}\\frac{A^{ijl}_{\\lambda}A^{*mok}_{\\lambda}}{\\omega-E_{\\lambda}}.
        \]
        
        The $A^{ijl}_{\lambda},A^{*mok}_{\lambda}$ are the three-particle part of the effective Hamiltonian's $\lambda$th eigenvectors. $\omega_{\lambda}$
        is the $\lambda$th eigenenergy.
 
        Parameters:
            omega_array : array of float energies over which the spectrum is calculated (shape: (M,))
            eta : Lorentzian broadening (float)
            eig31       : eigenenergies of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$))
            evec31       : row-eigenvectors of effective Hamiltonian. Their size depends on the effective Hamiltonian calculated, but they all have in common that 
            the first nBas entries pertain to the one-particle space (shape ($\lambda$,$\lambda$))
            nBas       : number of one-particle basis states. For the full effective Hamiltonian it is twice the number of restricted Hartree-Fock spatial orbitals. For the spin-adapted
            Hamiltonian it is the number of restricted Hartree-Fock spatial orbitals. (int)

        Returns:
            A(omega_array) : array of real values representing the three-particle spectrum over the energy range omega_array  (shape: (M,))
        """
        print("Calculating the spectrum - only 3p")
        start_time=time.time()
        evec_squared = evec31[nBas:, :] * evec31[nBas:, :].conj()  # shape (nBas, nEig)
        
        denom = eig31[:, np.newaxis].real  # shape (nEig, 1)
    
        # omega_eta = omega_array[np.newaxis, :] - denom + eta_arr[:, np.newaxis] # shape (nEig, N_omega)
        
        omega_eta = omega_array[np.newaxis, :] - denom + 1j*eta # shape (nEig, N_omega)
    
        weights = np.sum(evec_squared, axis=0)  # shape (nEig,)
    
        # # for i, (E, w) in enumerate(zip(eig31*Hartree, weights)):
        # #     print(f"Excitation {i}: E = {E:.3f}, weight = {w:.6f}")
        # for i, (E, w) in enumerate(zip(eig31-eta_arr, weights)):
        #     contrib = -1/np.pi * np.imag(w / (omega_array - E))
        #     plt.plot(omega_array, contrib, label=f"Exc {i}, w={w:.3e}")
        #     # plt.savefig("bse_vs_dyson/supp_"+mol_name+"_"+basis+"_"+nnn+".png", format='png', dpi=300)
        response = np.sum(weights[:, np.newaxis] / omega_eta, axis=0)  # shape (N_omega,)
        
        amplitudes=-1 / np.pi * np.imag(response)
        result = np.column_stack((omega_array.flatten(), amplitudes))
        end_time=time.time()
        elapsed=end_time-start_time
        print(f"Calculating spectrum took {elapsed:.2f} seconds")
        return result
    
#%% contribution analysis

    def getTopContributionsInEvec(self, eigen, evecs0, ao_labels=None, secondBorn=None,topN=3, MINVEC=-1, MAXVEC=-1,roundingLevel=5):
        """
        Determine the dominant basis-state contributions to effective Hamiltonian eigenvectors.
        
        For each eigenvector, the squared amplitudes :math:`|c_i|^2` of the basis-state
        coefficients are computed and the ``topN`` largest contributions are retained.
        Eigenvectors with degenerate (or nearly degenerate) eigenenergies are grouped
        according to their energy rounded to ``roundingLevel`` decimal places. The
        contributions of all eigenvectors within a group are summed and normalized.
        
        The resulting assignments can be returned either in terms of basis-state
        indices or translated to atomic-orbital labels if ``ao_labels`` is provided.
        
        Parameters
        ----------
        eigen : numpy.ndarray
            Eigenenergies of the effective Hamiltonian with shape ``(N,)``.
        
        evecs0 : numpy.ndarray
            Matrix of eigenvectors of the effective Hamiltonian. The expected shape is
            ``(N, N)`` with eigenvectors stored as columns. Internally, the matrix is
            transposed such that individual eigenvectors are processed row-wise.
        
        ao_labels : list[str] | None, optional
            Atomic-orbital labels used to translate basis-state indices into a
            human-readable representation. If ``None``, numerical labels are returned.
            Default is ``None``.
        
        secondBorn : bool | None, optional
            Whether the Second-Born basis-space mapping should be used when
            translating basis-state indices. If ``None``, the value of
            ``self.secondBorn`` is used. Default is ``None``.
        
        topN : int, optional
            Number of largest basis-state contributions retained for each eigenvector.
            Default is ``3``.
        
        MINVEC : int, optional
            Index of the first eigenvector to analyze. If negative, analysis starts
            from the first eigenvector. Default is ``-1``.
        
        MAXVEC : int, optional
            Index one past the last eigenvector to analyze. If negative, all
            eigenvectors are included. Default is ``-1``.
        
        roundingLevel : int, optional
            Number of decimal places used when grouping nearly degenerate
            eigenenergies. Default is ``5``.
        
        Returns
        -------
        dict[float, dict]
            Dictionary mapping rounded eigenenergies to normalized contribution
            dictionaries.
        
            The outer dictionary has the form
        
            .. code-block:: python
        
                {
                    energy_1: {label_1: weight_1, label_2: weight_2, ...},
                    energy_2: {label_1: weight_1, label_2: weight_2, ...},
                    ...
                }
        
            where the weights correspond to normalized summed contributions
            :math:`|c_i|^2` of the dominant basis states.
        
        Notes
        -----
        Only the ``topN`` largest contributions of each eigenvector are retained
        before grouping and normalization. Consequently, the returned weights
        represent the relative importance of the dominant basis states rather than
        the complete decomposition of the eigenvector.
        
        Degeneracies are identified by rounding eigenenergies to
        ``roundingLevel`` decimal places.
        """
       
        if secondBorn==None:
            secondBorn=self.secondBorn
            
        evecs0 = evecs0.T
        if ao_labels is not None:
            ao_labels = [lbl.rstrip() for lbl in ao_labels]
        
        if MINVEC < 0:
            MINVEC = 0
        if MAXVEC < 0:
            MAXVEC = len(evecs0)
    
        # Dictionary: rounded_energy → list of contribution dicts
        # Each dict: { index : magnitude }
        grouped = defaultdict(list)
    
        for i in range(MINVEC, MAXVEC):
    
            eigval = eigen[i]
            evec = evecs0[i]
    
            # 1. Take probabilities |c|² for the eigenvector
            probs = np.abs(evec) ** 2
    
            # 2. Put (prob, index) pairs and take the top N
            pairs = list(zip(probs, range(len(probs))))
            pairs.sort(reverse=True, key=lambda x: x[0])
            top = pairs[:topN]
    
            # 3. Build structure: [eigval, (prob1, idx1), ...]
            rounded_energy = round(float(eigval), roundingLevel)  # rounding level adjustable
    
            # 4. Store this eigenvector's contributions
            contrib_dict = {idx: prob for prob, idx in top}
            grouped[rounded_energy].append(contrib_dict)
    
        # 5. Sum + normalize contributions for each degenerate energy
        result = {}
    
        for energy, contrib_list in grouped.items():
            combined = defaultdict(float)
    
            # Sum contributions of all eigenvectors belonging to this energy
            for contrib in contrib_list:
                for idx, mag in contrib.items():
                    combined[idx] += mag
    
            # Normalize
            norm = sum(combined.values())
            if norm > 0:
                for k in combined:
                    combined[k] /= norm
    
            result[energy] = dict(combined)
        
        if ao_labels is not None:
            if not secondBorn:
                for energy in result:
                    result[energy] = {self.nspace_spatials_MCDE.translateToAOLabels(idx,ao_labels): val for idx, val in result[energy].items()}
            else:
                for energy in result:
                    result[energy] = {self.nspace_spatials_SB.translateToAOLabels(idx,ao_labels): val for idx, val in result[energy].items()}
        else:
            for energy in result:
                result[energy] = {self.nspace_spatials_MCDE.returnNumLabels(idx): val for idx, val in result[energy].items()}
        return result
        
    def getTopContributionsIn1Evec(self, eigen, evecs0, topN=10, ao_labels=None, secondBorn=None, roundingLevel=5):
        """
        Determine the dominant one-particle contributions to effective Hamiltonian eigenvectors.
        
        For each eigenvector, the squared amplitudes :math:`|c_i|^2` of the basis-state
        coefficients are computed and sorted in descending order. The `topN` largest
        contributions are retained for each eigenvector. Eigenvectors with degenerate
        (or nearly degenerate) eigenenergies are grouped according to their energy
        rounded to `roundingLevel` decimal places, and contributions from all
        eigenvectors in the group are summed.
        
        Unlike :meth:`getTopContributionsInEvec`, the summed contributions are not
        normalized. The results are returned as sorted lists of basis-state labels and
        their associated weights.
        
        Parameters
        -----
        eigen : numpy.ndarray
            Eigenenergies of the effective Hamiltonian with shape `(N,)`.
        
        evecs0 : numpy.ndarray
            Matrix of eigenvectors of the effective Hamiltonian. The expected shape is
            `(N, N)` with eigenvectors stored as columns. Internally, the matrix is
            transposed such that individual eigenvectors are processed row-wise.
        
        topN : int, optional
            Number of largest basis-state contributions retained for each eigenvector.
            If `topN <= 0`, all contributions are retained. Default is `10`.
        
        ao_labels : list[str] | None, optional
            Atomic-orbital labels. Currently unused by this method but retained for
            interface compatibility. Default is `None`.
        
        secondBorn : bool | None, optional
            If `None`, the value of `self.secondBorn` is used. Currently unused in
            the returned result but retained for interface compatibility.
            Default is `None`.
        
        roundingLevel : int, optional
            Number of decimal places used when grouping nearly degenerate
            eigenenergies. Default is `5`.
        
        Returns
        -----
        dict[float, list[tuple[str, float]]]
            Dictionary mapping rounded eigenenergies to sorted lists of
            `(label, weight)` pairs.
        
        ```
        The outer dictionary has the form
        
        .. code-block:: python
        
            {
                energy_1: [
                    ("label_1", weight_1),
                    ("label_2", weight_2),
                    ...
                ],
                energy_2: [
                    ("label_1", weight_1),
                    ("label_2", weight_2),
                    ...
                ],
                ...
            }
        
        where the labels correspond to basis-state occupations returned by
        ``self.nspace_spatials_MCDE.returnNumLabels`` and the weights are summed
        contributions :math:`|c_i|^2`.
        ```
        
        Notes
        -----
        Eigenvectors are grouped according to energies rounded to
        `roundingLevel` decimal places.
        
        The returned weights are not normalized. Consequently, the total weight
        associated with a given energy depends on both the number of grouped
        eigenvectors and the retained contributions.
        
        If `topN <= 0`, all basis-state contributions are retained before
        grouping.
        """

        if secondBorn==None:
            secondBorn=self.secondBorn
            
        evecs0 = evecs0.T
        if ao_labels is not None:
            ao_labels = [lbl.rstrip() for lbl in ao_labels]
        
        
       
        MINVEC = 0
        MAXVEC = len(evecs0)
   
        # Dictionary: rounded_energy → list of contribution dicts
        # Each dict: { index : magnitude }
        grouped = defaultdict(list)
    
        for i in range(MINVEC, MAXVEC):
             eigval = eigen[i]
             evec = evecs0[i]
     
             # 1. Take probabilities |c|² for the eigenvector
             probs = np.abs(evec) ** 2
             
             # 2. Put (prob, index) pairs and take the top N
             pairs = list(zip(probs, range(len(probs))))
             pairs.sort(reverse=True, key=lambda x: x[0])
             top=pairs[:topN] if topN>0 else pairs[:]
             
             # 3. Build structure: [eigval, (prob1, idx1), ...]
             rounded_energy = round(float(eigval), roundingLevel)  # rounding level adjustable
             # rounded_energy = eigval  # rounding level adjustable
     
             # 4. Store this eigenvector's contributions
             contrib_dict = {idx: prob for prob, idx in top}
             grouped[rounded_energy].append(contrib_dict)
             
     
        # 5. Sum + normalize contributions for each degenerate energy
        result = {}
     
        for energy, contrib_list in grouped.items():
            combined = defaultdict(float)
    
            # Sum contributions of all eigenvectors belonging to this energy
            for contrib in contrib_list:
                for idx, mag in contrib.items():
                    combined[idx] += mag
    
            # Normalize
            # norm = sum(combined.values())
            # if norm > 0:
            #     for k in combined:
            #         combined[k] /= norm
            sorted_items = sorted(
                combined.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            result[energy] = [
                (self.nspace_spatials_MCDE.returnNumLabels(idx), val)
                for idx, val in sorted_items
            ]
            # result[energy] = dict(
            #     sorted(
            #         (
            #             (self.nspace_spatials_MCDE.returnNumLabels(idx), val)
            #             for idx, val in combined.items()
            #         ),
            #         key=lambda x: x[1],
            #         reverse=True
            #     )
            # )
        
        # if ao_labels is not None:
        #     if not secondBorn:
        #         for energy in result:
        #             result[energy] = {self.nspace_spatials_MCDE.translateToAOLabels(idx,ao_labels): val for idx, val in result[energy].items()}
        #     else:
        #         for energy in result:
        #             result[energy] = {self.nspace_spatials_SB.translateToAOLabels(idx,ao_labels): val for idx, val in result[energy].items()}
        # else:
        #     for energy in result:
        #         result[energy] = {self.nspace_spatials_MCDE.returnNumLabels(idx): val for idx, val in result[energy].items()}
        return result

    
    def getTopContributionsIn2Evec(self, eigen, evecs0, topN=-1, ao_labels=None, secondBorn=None, roundingLevel=5):
        """
        Determine the dominant one-particle contributions to effective Hamiltonian eigenvectors.
        
        For each eigenvector, the squared amplitudes :math:`|c_i|^2` of the basis-state
        coefficients are computed and sorted in descending order. The `topN` largest
        contributions are retained for each eigenvector. Eigenvectors with degenerate
        (or nearly degenerate) eigenenergies are grouped according to their energy
        rounded to `roundingLevel` decimal places, and contributions from all
        eigenvectors in the group are summed. Unlike :meth:`getTopContributionsIn1Evec`,
        an additional aggregation step is introduced, in which contributions associated with
        different indices but mapping to the same label are summed together. Thus it guarantees that 
        each contribution label appears only once in the output for a given energy.
        In general, each three-particle label should appear twice, because of the doublet structure of
        the effective Hamiltonian:
            
            
        \[
        H_{\mathrm{MCDE}}
        =
        \\begin{pmatrix}
        \epsilon^{1p} & C^{D1} & C^{D2} \\\\
        [C^{D1}]^{\dagger} & \epsilon^{3p} + H^{D1} & C^{D1,D2} \\\\
        [C^{D2}]^{\dagger} & [C^{D1,D2}]^{\dagger} & \epsilon^{3p} + H^{D2}
        \\end{pmatrix}
        \]
            
 
        
        where $D1$ and $D2$ refer to the two states in the doublet. More info can be found in [arXiv:2607.20070](https://arxiv.org/pdf/2607.20070).
            
        Unlike :meth:`getTopContributionsInEvec`, the summed contributions are not
        normalized. The results are returned as sorted lists of basis-state labels and
        their associated weights.
        
        Parameters
        -----
        eigen : numpy.ndarray
            Eigenenergies of the effective Hamiltonian with shape `(N,)`.
        
        evecs0 : numpy.ndarray
            Matrix of eigenvectors of the effective Hamiltonian. The expected shape is
            `(N, N)` with eigenvectors stored as columns. Internally, the matrix is
            transposed such that individual eigenvectors are processed row-wise.
        
        topN : int, optional
            Number of largest basis-state contributions retained for each eigenvector.
            If `topN <= 0`, all contributions are retained. Default is `10`.
        
        ao_labels : list[str] | None, optional
            Atomic-orbital labels. Currently unused by this method but retained for
            interface compatibility. Default is `None`.
        
        secondBorn : bool | None, optional
            If `None`, the value of `self.secondBorn` is used. Currently unused in
            the returned result but retained for interface compatibility.
            Default is `None`.
        
        roundingLevel : int, optional
            Number of decimal places used when grouping nearly degenerate
            eigenenergies. Default is `5`.
        
        Returns
        -----
        dict[float, list[tuple[str, float]]]
            Dictionary mapping rounded eigenenergies to sorted lists of
            `(label, weight)` pairs.
        
        ```
        The outer dictionary has the form
        
        .. code-block:: python
        
            {
                energy_1: [
                    ("label_1", weight_1),
                    ("label_2", weight_2),
                    ...
                ],
                energy_2: [
                    ("label_1", weight_1),
                    ("label_2", weight_2),
                    ...
                ],
                ...
            }
        
        where the labels correspond to basis-state occupations returned by
        ``self.nspace_spatials_MCDE.returnNumLabels`` and the weights are summed
        contributions :math:`|c_i|^2`.
        ```
        
        Notes
        -----
        Eigenvectors are grouped according to energies rounded to
        `roundingLevel` decimal places.
        
        The returned weights are not normalized. Consequently, the total weight
        associated with a given energy depends on both the number of grouped
        eigenvectors and the retained contributions.
        
        If `topN <= 0`, all basis-state contributions are retained before
        grouping.
        """
        if secondBorn==None:
            secondBorn=self.secondBorn
            
        evecs0 = evecs0.T
        if ao_labels is not None:
            ao_labels = [lbl.rstrip() for lbl in ao_labels]
        
        
       
        MINVEC = 0
        MAXVEC = len(evecs0)
   
        # Dictionary: rounded_energy → list of contribution dicts
        # Each dict: { index : magnitude }
        grouped = defaultdict(list)
    
        for i in range(MINVEC, MAXVEC):
             eigval = eigen[i]
             evec = evecs0[i]
     
             # 1. Take probabilities |c|² for the eigenvector
             probs = np.abs(evec) ** 2
             
             # 2. Put (prob, index) pairs and take the top N
             pairs = list(zip(probs, range(len(probs))))
             pairs.sort(reverse=True, key=lambda x: x[0])
             top= pairs[:] if topN<0 else pairs[:topN]
             
             # 3. Build structure: [eigval, (prob1, idx1), ...]
             rounded_energy = round(float(eigval), roundingLevel)  # rounding level adjustable
             # rounded_energy = eigval  # rounding level adjustable
     
             # 4. Store this eigenvector's contributions
             contrib_dict = {idx: prob for prob, idx in top}
             grouped[rounded_energy].append(contrib_dict)
             
     
        # 5. Sum + normalize contributions for each degenerate energy
        result = {}
        for energy, contrib_list in grouped.items():
            combined = defaultdict(float)

            # First combine contributions using the original index
            for contrib in contrib_list:
                for idx, mag in contrib.items():
                    combined[idx] += mag

            # Then translate index -> label and combine identical labels
            combined_labels = defaultdict(float)

            for idx, mag in combined.items():
                label = self.nspace_spatials_MCDE.returnNumLabels(idx)
                combined_labels[label] += mag

            # Sort by total contribution
            sorted_items = sorted(
                combined_labels.items(),
                key=lambda x: x[1],
                reverse=True
            )

            result[energy] = sorted_items     
        return result
