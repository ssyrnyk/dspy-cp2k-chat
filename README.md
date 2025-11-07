# Notes and painpoints

## Files
### cp2k.inp
Files in geometry optimization (start/ and end/) will have cp2k.inp. This expects cp2k.xyz and should have the bottom 2 layers frozen for you already IF YOU USE THE SAME SLAB AS GaN/*

Just rename the geometry you want to optimize to "cp2k.xyz" and then submit_cp2k.pl (...) cp2k.inp

### NEB

The two main files are driver.py and CP2KD.py for the run. `driver.py` tells ASE how to run the NEB. Generate this file with `python3 make_driver.py --nimages=(NUMBER)`. I've made `make_driver.py` to make it easier
to set up the NEB calculation.
You can use it as:

make_driver.py [-h] --nimages NIMAGES [--useprebead USEPREBEAD] (if you have a list of guess NEB beads)
                      [--prebead_pattern PREBEAD_PATTERN] (The naming convention of your guess NEB beads, ie IM*.xyz
                      [--cutoff CUTOFF] (pw cutoff, default 600Ry)
                      [--charge CHARGE] (default 0)
                      [--multiplicity MULTIPLICITY] (default 1)
                      [--cp2k_binary CP2K_BINARY] (default cp2k.psmp)
                      [--cell CELL] (comma separated list, default 19.473530671280287, 20.744, 30.0)
                      [--freeze FREEZE] (comma separated list, default lower 2 layers of the slab)
                      [--output OUTPUT] (default driver.py)
