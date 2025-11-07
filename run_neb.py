#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-generated NEB script
Generated with:
    python generate_neb_script.py --nimages 7 --useprebead False --prebead_pattern "IM*alum*.xyz"
"""

import os, glob, numpy as np
from ase import io
from ase.neb import NEB
from ase.optimize import MDMin
from ase.constraints import FixAtoms
from ase.io import read, write
from CP2KD import CP2K, CP2KSECTIONS

helpers = CP2KSECTIONS()
NIMAGES = 7
USEPREBEAD = False
PREBEAD_PATTERN = 'IM*alum*.xyz'
CELL = np.array([19.47353067, 20.744, 30])
FREEZE = [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27, 40, 41, 42, 43, 44, 45, 46, 47, 60, 61, 62, 63, 64, 65, 66, 67, 80, 81, 82, 83, 84, 85, 86, 87, 100, 101, 102, 103, 104, 105, 106, 107, 119, 120, 121, 122, 123, 124, 125, 126, 139, 140, 141, 142, 143, 144, 145, 146, 159, 160, 161, 162, 163, 164, 165, 166, 179, 180, 181, 182, 183, 184, 185, 186, 199, 200, 201, 202, 203, 204, 205, 206, 218, 219, 220, 221, 222, 223, 224, 225, 238, 239, 240, 241, 242, 243, 244, 245, 258, 259, 260, 261, 262, 263, 264, 265, 278, 279, 280, 281, 282, 283, 284, 285, 297, 298, 299, 300, 301, 302, 303, 304, 317, 318, 319, 320, 321, 322, 323, 324, 337, 338, 339, 340, 341, 342, 343, 344, 357, 358, 359, 360, 361, 362, 363, 364, 377, 378, 379, 380, 381, 382, 383, 384, 397, 398, 399, 400, 401, 402, 403, 404, 417, 418, 419, 420, 421, 422, 423, 424, 437, 438, 439, 440, 441, 442, 443, 444, 457, 458, 459, 460, 461, 462, 463, 464]

traj_path = os.path.join(os.getcwd(), "A2B.traj")

# --- Restart logic ---
if os.path.isfile(traj_path) and os.path.getsize(traj_path) > 0:
    print("Found A2B.traj, checking contents...")
    try:
        images = io.read(traj_path + "@-0:")
        if len(images) == 0:
            print("A2B.traj is empty or unreadable, starting from scratch.")
            raise ValueError("Empty traj file")
        images = images[-NIMAGES:]
        print(f"Restarting from traj with {len(images)} images.")
    except Exception as e:
        print(f"Error reading A2B.traj ({e}), starting from scratch.")
        images = None
else:
    print("No valid A2B.traj file found, starting from scratch.")
    images = None

# --- Build initial NEB path ---
if images is None:
    if USEPREBEAD:
        print(f"Using pre-bead files matching pattern: {PREBEAD_PATTERN}")
        image_list = glob.glob(PREBEAD_PATTERN)
        image_list.sort()
        if len(image_list) == 0:
            raise FileNotFoundError(f"No files matched pre-bead pattern '{PREBEAD_PATTERN}'")
        images = [io.read(img) for img in image_list]
        neb = NEB(images, climb=True)
    else:
        print("Interpolating NEB images between start.xyz and end.xyz")
        initial = io.read('start.xyz')
        final = io.read('end.xyz')
        images = [initial] + [initial.copy() for i in range(NIMAGES - 2)] + [final]
        neb = NEB(images, climb=False)
        neb.interpolate()

# --- Setup calculators and constraints ---
calcs = []
for image in images:
    image.cell = CELL
    image.center()
    image.pbc = np.array([True, True, True])

    calc = CP2K(
        atoms=image,
        kinds=[
            helpers.PBE_kinds['H'], helpers.PBE_kinds['Cl'],
            helpers.PBE_kinds['C'], helpers.PBE_kinds['Ga'],
            helpers.PBE_kinds['Al'], helpers.PBE_kinds['In'],
            helpers.PBE_kinds['As'], helpers.PBE_kinds['B'],
            helpers.PBE_kinds['N'],
        ],
        multiplicity="1",
        binary=["cp2k.psmp"],
        xtb=True,
        charge="0",
        cutoff="600"
    )
    calcs.append(calc)
    image.set_calculator(calc)
    froze = FixAtoms(indices=FREEZE)
    image.set_constraint(froze)

# --- Optimize NEB path ---
neb = NEB(images, climb=False)
optimizer = MDMin(neb, trajectory='A2B.traj')
optimizer.run(fmax=0.1)
neb.climb = True
optimizer.run(fmax=0.067)
