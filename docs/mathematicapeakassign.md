# Peak assignment postprocessing

Once the MCDE algorithm has produced the spectra file for the lower basis set and higher basis set, as well as created the adjacent peak assignment files, it is possible to run a code which searches for peaks over the two basis sets of similar composition, and tries to extrapolate them to the full basis set according to van Setten, Weigend, Evers. JCTC 9, 232 (2013).

This time the code requires the Wolfram Mathematica 15.0 suite to work (we cannot guarantee it will work for older versions). A python version is being developed.

*[Mathematica notebook with example files](../src/peak_assignment_postprocessing)*

## <a id="tz2qz"></a> Creating the lower basis MO to higher basis MO correlation 

The one- and three-particle terms in the MCDE are based on the energy ranking of the RHF MO in both basis sets. This ranking can change from going to a lower basis to a higher basis, thus a term in e.g. aug-cc-pvdz that goes like ```[1,2,3]``` might not be equivalent to aug-cc-pvtz ```[1,2,3]```, because the 3rd MO in aug-cc-pvdz is in fact the 4th MO in aug-cc-pvtz. We decide this by looking at the top AO contributions in both basis sets MO. If for a given MO they are qualitatively the same in both basis sets, we say that the energy ordering did not change for this MO, and if otherwise, we search for the MOs which corresponds the best.

The comparison is done by evaluating the overlap matrix between the lower basis and higher basis RHF eigenvectors. The matrix size is given by the lower basis rank.

The file [```AOanalysis_cross.py```]() creates the correlation files by running (needs PySCF)

```bash
   python AOanalysis_cross.py <ATOMNAME> <GEOMETRY> <LOWERBASIS> <HIGHERBASIS>
```
For example for Neon with lower basis aug-cc-pvtz and higher basis aug-cc-pvqz, we would have

```bash
   python AOanalysis_cross.py "Ne" "Ne 0 0 0" "augccpvtz" "augccpvqz"
```

The script creates two files (again for Neon): NeAOMOassign_cross.txt and NeAOMOassign_cross_quickassign.csv.

## \*AOMOassign_cross.txt and \*AOMOassign_cross_quickassign.csv

The \*AOMOassign_cross.txt file contains the overlap information of the lower basis (here with ```TZ```) MO
with the higher basis MO (here with ```QZ```). The snippet below of the NeAOMOassign_cross.txt file shows
the top 3 atomic orbital contributions of the 0th TZ MO, and the top 3 atomic orbital contributions of the QZ MO
with the biggest overlap, which is here the 0th QZ. Then it continues with the next TZ MO. There are as many
entries, as there are lower basis MO.

```
TZ 0 with deg[                                                                                         
  0:    0 Ne 1s    (99.79%)+   0 Ne 3s    (0.2%)+   0 Ne 4s    (0.0%)                                  
] has biggest MO overlap with QZ 0 with deg[                                                           
  0:    0 Ne 1s    (99.96%)+   0 Ne 3s    (0.04%)+   0 Ne 4s    (0.0%)                                 
] with 100.0% weight                                                                                   
 #######################                                                                               
TZ 1 with deg[                                                                                         
  1:    0 Ne 2s    (68.6%)+   0 Ne 4s    (25.2%)+   0 Ne 3s    (6.19%)                                 
] has biggest MO overlap with QZ 1 with deg[                                                           
  1:    0 Ne 4s    (54.12%)+   0 Ne 2s    (20.8%)+   0 Ne 3s    (13.84%)                               
] with 100.0% weight                                                                                   
 #######################                                                                               
TZ 2 with deg[                                                                                         
  2:    0 Ne 3px   (27.94%)+   0 Ne 2px   (19.17%)+   0 Ne 3pz   (13.22%),                             
  3:    0 Ne 3px   (18.78%)+   0 Ne 3py   (14.54%)+   0 Ne 3pz   (13.88%),                             
  4:    0 Ne 3py   (26.63%)+   0 Ne 3pz   (20.09%)+   0 Ne 2py   (18.27%)                              
] has biggest MO overlap with QZ 2 with deg[                                                           
  2:    0 Ne 4px   (37.4%)+   0 Ne 3px   (25.52%)+   0 Ne 5px   (10.62%),                              
  3:    0 Ne 4py   (41.81%)+   0 Ne 3py   (28.53%)+   0 Ne 5py   (11.87%),                             
  4:    0 Ne 4pz   (40.74%)+   0 Ne 3pz   (27.8%)+   0 Ne 5pz   (11.57%)                               
] with 93.43% weight
...
```
Important for the peak assignment postprocessing is the NeAOMOassign_cross_quickassign.csv file.
The file contains a column with the higher basis set MO in the energy order of the TZ. So if e.g. the 5th row
shows the number 7 it means that the 5th TZ MO has the biggest overlap with the 7th QZ MO.

```
0.0000000000
1.0000000000
2.0000000000
3.0000000000
4.0000000000
7.0000000000
6.0000000000
5.0000000000
8.0000000000
...
```

## number of basis states

nBas can be got with the help of PySCF by running the following code

```python
from pyscf import gto
from pyscf import scf
import numpy as np

NAME="Ne"
ATOM="Ne 0 0 0"
MOL1="augccpvtz"
MOL2="augccpvqz"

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

```

## postprocessing.nb

To get the complete basis set limit and graphical outputs as well as LaTeX documentation, one needs
to load in the `postprocessing.nb` file the [spectral data](./spectraldata.md), the [peak assignment data](./peakassignpreprocess.md), and the [MO correlation file](#tz2qz).  

The `postprocessing.nb` implements a workflow for comparing the spectral information obtained from two different basis sets for the same molecule. The two calculations are referred to as TZ (lower basis) and QZ (higher basis) throughout the code.

The main objective is to identify spectral peaks that can be considered equivalent between the two calculations. To do so, the code uses both the positions of the peaks and the contributions associated with the corresponding eigenstates. Once a pair of corresponding peaks has been identified, their energies are used to perform a linear extrapolation towards the complete basis set (CBS) limit.

The procedure can be divided into five main stages:

1. Reading and processing the peak-assignment information generated by the two calculations. E.g.
```Mathematica
specQZ = 
  pl2snorm@
   ToExpression@
    Import[FileNameJoin[{NotebookDirectory[], 
       "Ne@augccpvqz_lanczos_Ne 0 0 0_5000_-3.50.0G3shift_0.csv"}], 
     "CSV"];
specTZ = 
  pl2snorm@
   ToExpression@
    Import[FileNameJoin[{NotebookDirectory[], 
       "Ne@augccpvtz_lanczos_Ne 0 0 0_5000_-3.50.0G3shift_0.csv"}], 
     "CSV"];
InputPeakAssignTZ = 
  Import[FileNameJoin[{NotebookDirectory[], 
     "2peak_assignment_lanczos_Ne@augccpvtz_lanczos_Ne 0 0 0_5000.txt"}],
    "Text"];
InputPeakAssignQZ = 
  Import[FileNameJoin[{NotebookDirectory[], 
     "2peak_assignment_lanczos_Ne@augccpvqz_lanczos_Ne 0 0 0_5000.txt"}],
    "Text"];
TZ2QZ = Flatten@
   Import[FileNameJoin[{NotebookDirectory[], 
      "NeAOMOassign_cross_quickassign.csv"}], "CSV"];
```
2. Identifying spectral peaks and associating them with nearby eigenenergies.
E.g.,
```Mathematica
{radiusenergy, acceptanceradius} = {.01, .03};
WEIGHTEDFIRSTPARTICLE = False;
INTTHRESHOLD = 10^-7;
numberlanczos = 5000;
basis=1/({46,80});
molname="Ne";
plotrange = {-2.5, -0.4};
savedir = NotebookDirectory[];
{TableAccept,TableReject}=SelectPeaksInts[specQZ,specTZ,InputPeakAssignQZ,InputPeakAssignTZ,TZ2QZ,plotrange,radiusenergy,acceptanceradius];
```
3. Comparing the peak assignments from the two basis sets and identifying corresponding peaks.
4. Performing a linear extrapolation of the matched peak energies to obtain the CBS estimates.
5. Generating plots and LaTeX tables to present the results.
Points 3-5 in below example:
```Mathematica
toplotNe = 
  RoutineCreateCBSAndSave[specQZ, specTZ, InputPeakAssignTZ, 
   InputPeakAssignQZ, TZ2QZ, TableAccept, basis, CREATESUBPLOTS, 
   plotrange, savedir, molname, radiusenergy, acceptanceradius, 
   numberlanczos];
VisualizeCBS[toplotNe,.001]
```
---

### Explanation of the Mathematica notebook

The function `energyQ` determines whether a line of text contains an energy value:

```mathematica
energyQ[s_] := 
 StringMatchQ[StringTrim[s], 
  RegularExpression["^-?[0-9]+\\.[0-9]+$"]];
```

It recognises decimal numbers, including negative values. These lines are used to identify the beginning of each new energy block in the assignment files.

The functions `CreatePeakAssignTableQZ` and `CreatePeakAssignTableTZ` subsequently split the input text into blocks. Each block contains an energy followed by the contributions associated with that energy.

The result is a structured Mathematica table in which each entry contains an energy and the contributions associated with it.

### 2.2 Putting the two assignment schemes on a common footing

An important step is the conversion of the TZ assignment indices into the corresponding QZ indices.

This is performed by:

```mathematica
ChangeTZ2QZassign[list_, tzqz_] := 
 Table[tzqz[[list[[d]] + 1]], {d, Length@list}]
```

The purpose of this function is to translate the indices appearing in the TZ calculation into the corresponding indices of the QZ calculation.

This is necessary because the two basis sets can have different index labelling schemes. Directly comparing their original indices would therefore not necessarily identify equivalent contributions.

The mapping supplied through `TZ2QZ` makes it possible to express the TZ contributions using the QZ index convention. Consequently, the contributions from both calculations can be compared on a common basis.

The code contains several versions of the assignment-parsing functions:

- `CreatePeakAssignTableQZ`
- `CreatePeakAssignTableTZ`
- `CreatePeakAssignTableQZInts`
- `CreatePeakAssignTableTZInts`
- `CreatePeakAssignTableQZIntsAllContr`
- `CreatePeakAssignTableTZIntsAllContr`

The versions containing `Ints` also retain the numerical intensity or weight associated with each contribution.

The versions containing `AllContr` retain all the contributions found in the relevant energy blocks, rather than restricting the parsed information to only the first few contributions.

They also filter the assignment energies according to the requested plot range, extended by a configurable margin called `SCANMARGINPLOTRANGE`.

The resulting data structure contains three elements:

- The energy associated with the eigenstate.
- The list of its contribution indices.
- The corresponding contribution intensities.

The number of contributions subsequently considered when comparing two assignments is controlled by the global parameter `CONTRCONSIDER`.

---

## 3. Identifying and matching peaks between the two basis sets

The main matching procedure is implemented in:

```mathematica
SelectPeaksInts[...]
```

This is one of the central functions of the entire code.

### 3.1 Selecting spectral peaks

The first step is to extract the spectral peaks from the two calculated spectra:

```mathematica
specQZ = Select[GetPeaks@specQZ0 // N, ...];
specTZ = Select[GetPeaks@specTZ0 // N, ...];
```

The function `GetPeaks` identifies the peaks in each spectrum.

The resulting peaks are filtered using two conditions:

1. Their energies must lie within the requested energy range, `plotrange`.
2. Their intensities must be greater than or equal to `INTTHRESHOLD`.

This removes peaks outside the region of interest and peaks whose intensities are too small to be considered relevant.

Each retained spectral peak is represented by its energy and intensity.

### 3.2 Associating spectral peaks with eigenenergies

A distinction is made throughout the code between the energy of a spectral peak and the energy of an eigenstate appearing in the peak-assignment output.

These two energies are not necessarily identical.

The code therefore searches for eigenstates whose energies lie within a specified distance of each spectral peak.

This is accomplished using:

```mathematica
FindMatches[tab_, energy_, radius_] := 
 Select[tab, Abs[#[[1]] - energy] <= radius &]
```

For each spectral peak, the function searches the corresponding assignment table and selects all eigenstates satisfying:

\[
|E_{\mathrm{eigen}}-E_{\mathrm{peak}}|
\leq R_1
\]

where \(R_1\) is controlled by the parameter `radiusenergy`.

In other words, `radiusenergy` defines the maximum permitted energy separation between a spectral peak and an eigenenergy in the assignment file.

The procedure is performed independently for TZ and QZ.

This produces two collections of candidate assignments, `QZFlat` and `TZFlat`, which contain the spectral peak associated with each candidate and the corresponding eigenstate contributions.

### 3.3 Comparing the assignments from TZ and QZ

The code then compares every possible QZ candidate with every possible TZ candidate.

For each pair, it calculates three quantities.

**A. Number of common contributions**

The first `CONTRCONSIDER` contribution indices of each assignment are extracted:

```mathematica
dq = QZFlat[[i, 3, 1 ;; CONTRCONSIDER]]
dt = TZFlat[[j, 3, 1 ;; CONTRCONSIDER]]
```

The number of common indices is then calculated:

\[
N_{\mathrm{common}}
=
\left|D_{\mathrm{QZ}}\cap D_{\mathrm{TZ}}\right|
\]

where \(D_{\mathrm{QZ}}\) and \(D_{\mathrm{TZ}}\) represent the selected contribution indices for the two calculations.

A pair can only be accepted as a candidate match if:

\[
N_{\mathrm{common}}>0
\]

This means that the two eigenstates must share at least one of their leading contributions.

The parameter `WEIGHTEDFIRSTPARTICLE` can provide an additional preference for assignments whose first contribution is identical and contains a single index. When its conditions are satisfied, two points are added to the matching score.

**B. Difference between the eigenenergies**

The code calculates:

\[
\Delta E_{\mathrm{eigen}}
=
|E_{\mathrm{eigen,QZ}}-E_{\mathrm{eigen,TZ}}|
\]

This difference must be smaller than or equal to `acceptanceradius`.

**C. Difference between the spectral peak positions**

The code also calculates:

\[
\Delta E_{\mathrm{peak}}
=
|E_{\mathrm{peak,QZ}}-E_{\mathrm{peak,TZ}}|
\]

This difference must also be smaller than or equal to `acceptanceradius`.

Consequently, a candidate pair is only retained when it satisfies all three requirements:

- At least one common contribution index.
- Sufficiently similar eigenenergies.
- Sufficiently similar spectral peak energies.

The two energy conditions are important because common contributions alone do not guarantee that two peaks correspond to the same spectral feature.

**D. Difference in spectral intensities**

Finally, the difference between the intensities of the two spectral peaks is calculated:

\[
\Delta I=|I_{\mathrm{QZ}}-I_{\mathrm{TZ}}|
\]

This quantity is not used as a strict acceptance condition. Instead, it is used when ranking the candidate matches.

### 3.4 Ranking and selecting the matches

The candidate matches are sorted according to:

```mathematica
SortBy[matches, {-#[[1]], #[[2]], #[[3]]} &]
```

This prioritises:

1. The largest number of common contribution indices.
2. The smallest difference between the eigenenergies.
3. The smallest difference between the spectral peak intensities.

The code then uses a greedy selection procedure to avoid assigning the same QZ candidate or TZ candidate to multiple matches.

Once a candidate has been selected, its indices are recorded in `usedQZ` and `usedTZ`. Any subsequent candidate that attempts to reuse one of these assignments is discarded.

A final filtering step removes repeated matches associated with an already-selected TZ or QZ spectral peak energy.

The accepted matches are stored in `TableAccept1`, while a second list, `TableReject`, is also returned.

Each accepted entry contains the following information:

- The TZ eigenenergy and its associated spectral peak.
- The QZ eigenenergy and its associated spectral peak.
- The contributions and their intensities for the TZ assignment.
- The contributions and their intensities for the QZ assignment.

At this point, the code has identified a collection of corresponding spectral peaks between the two basis sets.

---

## 4. Linear extrapolation to the CBS limit

The central extrapolation procedure is implemented in:

```mathematica
RoutineCreateCBSAndSave[...]
```

The function receives the accepted matches, the two basis-set parameters, and the other information needed for processing and exporting the results.

### 4.1 Extracting the matched spectral peak energies

The code first extracts the TZ and QZ spectral peak energies from `TableAccept1`:

```mathematica
joined = ({TableAccept1[[All, 1, 2, 1]]}~
   Join~{TableAccept1[[All, 2, 2, 1]]})\[Transpose];
```

For each accepted match, this produces a pair of energies:

\[
(E_{\mathrm{TZ}},E_{\mathrm{QZ}})
\]

These are the spectral peak energies, rather than the eigenenergies used internally for matching the assignments.

The two values are associated with their respective basis-set parameters:

```mathematica
dadeb = Table[
  {basis[[jj]], joined[[ii, jj]]},
  {ii, 1, Dimensions[joined][[1]]},
  {jj, 1, Dimensions[joined][[2]]}
] // N;
```

Thus, each matched peak generates two data points:

\[
(x_{\mathrm{TZ}},E_{\mathrm{TZ}})
\]

and

\[
(x_{\mathrm{QZ}},E_{\mathrm{QZ}})
\]

where \(x_{\mathrm{TZ}}\) and \(x_{\mathrm{QZ}}\) are the corresponding entries in the `basis` array.

### 4.2 Performing the linear fit

For each matched pair, the code performs a linear fit:

```mathematica
lmf = Table[LinearModelFit[dd, x, x] // Normal, {dd, dadeb}];
```

The fitted function has the form:

\[
E(x)=a+bx
\]

where:

- \(a\) is the intercept.
- \(b\) is the slope.
- \(x\) is the basis-set extrapolation parameter.

The fit is then evaluated at \(x=0\):

```mathematica
lmfs = (-lmf /. x -> 0);
```

Therefore, the CBS energy assigned to each matched peak is:

\[
\boxed{E_{\mathrm{CBS}}=-E(0)=-a}
\]

The minus sign is explicitly imposed by the code. Its physical interpretation depends on the energy sign convention used in the input spectra.

The extrapolation assumes that the spectral peak energy varies linearly with the chosen basis-set parameter and that setting this parameter to zero corresponds to the complete basis set limit.

The code also calculates:

```mathematica
cbsplotdata = {-lmfs, TableAccept1[[All, 2, 2, 2]]}\[Transpose];
```

This associates each CBS energy with the intensity of the corresponding QZ spectral peak.

Importantly, the code extrapolates the **peak energies**, not the intensities. The intensity used for the CBS representation is inherited from the QZ calculation.

### 4.3 Organising and removing repeated CBS peaks

The next part of the function combines the information into a common data structure containing:

- The TZ spectral peak.
- The QZ spectral peak.
- The CBS-extrapolated peak.
- The TZ contribution indices and intensities.
- The QZ contribution indices and intensities.
- The original eigenenergy and spectral peak information for both calculations.

The resulting data are sorted according to the CBS energy.

The code then groups entries that have identical TZ, QZ, and CBS peak information and retains only the first occurrence of each group.

This produces the final collection of unique matched peaks.

### 4.4 Preparing the CBS spectrum

The final spectral data are assembled using:

```mathematica
cbsdata = {
  Ha2eV2[...QZ...],
  Ha2eV2[...TZ...],
  Ha2eV2[...CBS...]
};
```

The function `Ha2eV2` converts the energy coordinate from Hartree to electronvolts using:

\[
1\ \mathrm{Hartree}=27.2114\ \mathrm{eV}
\]

The intensities remain unchanged.

The resulting output contains three spectral datasets:

1. The selected QZ peaks.
2. The selected TZ peaks.
3. The corresponding CBS-extrapolated peaks.

These are the main spectral data returned by `RoutineCreateCBSAndSave`.

---

## 5. Visualisation of the selected peaks

The function `CreateCBSPlotsPerPeakAndExport` generates an individual PDF figure for every selected peak.

Each figure contains two spectral plots and two energy timelines.

### 5.1 Upper spectral plot

The function `VisualizeCBSSingleOutPEaks` constructs the upper plot using six datasets:

- The selected QZ peak.
- The selected TZ peak.
- The selected CBS peak.
- The full QZ spectrum.
- The full TZ spectrum.
- The full CBS spectrum.

The selected peaks are represented using blue, red, and black curves, respectively.

The full spectra are plotted with reduced opacity.

A green shaded region is drawn around the selected QZ peak position. Its width is determined by `acceptanceradius`.

This provides a visual representation of the energy tolerance used when comparing the spectral peaks.

### 5.2 Middle spectral plot

The middle plot displays the selected QZ, TZ, and CBS peaks together with the original full QZ and TZ spectra.

The original QZ and TZ spectra are represented using purple and orange curves.

This provides a comparison between the individual matched peaks and the broader spectral structures from which they were selected.

### 5.3 Lower energy timelines

The two calls to `TimelineChart` display the relationship between the spectral peak energy (SP) and the associated eigenenergy (EP) for the QZ and TZ calculations.

The distance between these two energies is:

\[
\Delta E=|E_{\mathrm{EP}}-E_{\mathrm{SP}}|
\]

The timeline also displays `RADIUS1`, which corresponds to `radiusenergy`.

This makes it possible to visually assess how close the spectral peak lies to the eigenenergy associated with its assignment.

---

## 6. Generation of LaTeX tables

The functions `ContrToLaTeX2`, `CutDownContr`, and `ExportSubTeX` generate LaTeX tables containing the selected peak and assignment information.

The main table contains seven columns, organised into three energy columns and two pairs of contribution and intensity columns.

The energy columns contain:

- The TZ peak energy.
- The QZ peak energy.
- The CBS-extrapolated peak energy.

The remaining columns show the contribution indices and their associated intensities for TZ and QZ.

The energy values are converted to electronvolts and formatted to three decimal places. The intensities are formatted to four decimal places.

The first `CONTRCONSIDER` contributions are highlighted in yellow. These are the contributions used in the peak-matching procedure.

The code also identifies identical contribution descriptors between TZ and QZ. To avoid numerical precision issues, the descriptors are rounded to \(10^{-6}\) before comparison.

When matching descriptors are found, TikZ lines are drawn between their corresponding entries in the table.

This provides a visual indication of which contributions are shared between the two basis sets.

The generated LaTeX report can also include the individual PDF figures produced for the selected peaks, together with information describing the calculation and the parameters used.

---

## 7. Main parameters controlling the analysis

Several global parameters determine the behaviour of the analysis.

| Parameter | Function |
|---|---|
| `plotrange` | Defines the energy interval in which the spectral peaks and assignment energies are considered. |
| `INTTHRESHOLD` | Minimum intensity required for a spectral peak to be retained. |
| `radiusenergy` | Maximum distance between a spectral peak and a candidate eigenenergy. |
| `acceptanceradius` | Maximum allowed differences between the TZ and QZ eigenenergies and between their spectral peak positions. |
| `SCANMARGINPLOTRANGE` | Extends the energy interval when searching the assignment files. |
| `CONTRCONSIDER` | Number of leading contributions considered when matching assignments. |
| `DISPLAYCONTR` | Number of contributions displayed in the final report. |
| `WEIGHTEDFIRSTPARTICLE` | Controls the additional matching preference for a particular first-contribution condition. |
| `basis` | Contains the two basis-set parameters used in the linear extrapolation. |
| `numberlanczos` | Number of Lanczos iterations, recorded in the report metadata. |

The energies and energy tolerances are handled internally in Hartree in the main analysis, while the plotting and report-generation functions convert the energy values to electronvolts where appropriate.

---

## 8. Important assumptions and considerations

There are several points worth keeping in mind when interpreting the results.

**The extrapolation variable must be chosen consistently.**

The code performs the linear fit against the values supplied in `basis` and evaluates the resulting function at zero.

The report metadata calculates the number of spatial orbitals as:

```mathematica
IntegerPart[1/(basis[[i]])]
```

This suggests that `basis` represents the reciprocal of the number of spatial orbitals. Under that interpretation, the extrapolation corresponds to:

\[
N_{\mathrm{orb}}\rightarrow\infty
\qquad\Longleftrightarrow\qquad
x=\frac{1}{N_{\mathrm{orb}}}\rightarrow 0
\]

The actual definition of `basis` is not included in the supplied code, however, so this interpretation should be checked against the code that initialises that variable.

**The extrapolation uses only two basis-set results.**

Each CBS energy is obtained from one TZ point and one QZ point. Consequently, the linear fit is simply the straight line through those two values.

There is no independent test of linear convergence, no uncertainty estimate from additional basis sets, and no statistical assessment of the extrapolation.

**Matching depends on the leading contributions.**

The assignment comparison is based on the first `CONTRCONSIDER` contributions. Contributions further down the list do not influence the overlap score, even though they may be retained and displayed in the final output.

**The intensity difference is a ranking criterion, not an acceptance criterion.**

The intensity difference helps prioritise matches when the other criteria are satisfied, but it does not independently determine whether a candidate pair is accepted.

**The parser makes assumptions about the input format.**

The assignment-reading functions remove the last line of the input text before processing it. They also identify energy lines using a strict decimal-number format. The input files must therefore follow the expected formatting conventions.

**The rejected-match output warrants checking.**

The candidate-generation stage already requires the eigenenergy difference to be no greater than `acceptanceradius`. The subsequent selection stage tests that same condition again to distinguish accepted from rejected candidates.

As a result, under normal operation, candidates reaching that stage should pass the second test as well, meaning `TableReject` will generally remain empty.

---

## 9. Overall summary

The code provides an automated procedure for identifying corresponding spectral peaks obtained using two different basis sets and estimating their CBS energies.

The matching is based on three complementary criteria: similarity of the leading eigenstate contributions, proximity of the associated eigenenergies, and proximity of the spectral peak positions.

Once corresponding peaks have been identified, their spectral energies are used to construct a linear relationship with the basis-set extrapolation parameter. Evaluating this relationship at zero, with the sign convention implemented in the code, gives the CBS-extrapolated peak energy.

Finally, the code generates a CBS spectral dataset, individual peak comparison plots, and LaTeX tables documenting the energies and the contributions associated with each matched peak.

The overall strategy therefore combines **spectral peak matching, eigenstate assignment comparison, linear basis-set extrapolation, and automated visualisation and reporting**.