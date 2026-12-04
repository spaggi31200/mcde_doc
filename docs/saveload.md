# Saving and Loading the MCDE object

The initialized MCDE object will also save the effective Hamiltonian, regardless if it was obtained through the [full effective Hamiltonian](./examplefull.md), or the [spin-adapted effective Hamiltonian](./examplesa.md). It is thus useful to save the MCDE object on the hard disk, and then one can load it in another calculation later in the RAM.

To save the MCDE object it suffices to call

```python
#gnew = MCDE31.MCDE(...)

#... calculations

gnew.saveMCDE("filename")
```

The MCDE object will be saved as `filename.npz` in the local folder.

To load the MCDE object call

```python
gnew = MCDE31.MCDE.loadMCDE("filename")
```
Note how the suffix `.npz` is not needed to be added.