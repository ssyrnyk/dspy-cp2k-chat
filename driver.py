#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  6 14:31:30 2021

@author: randon
Example program to use CP2KD.py
"""

from ase import io
from ase import io
import os
from ase.neb import NEB
from ase.mep.dyneb import DyNEB
from ase.optimize import BFGS, MDMin, FIRE
from ase.visualize import view
import numpy as np
from CP2KD import CP2K, CP2KSECTIONS
from ase.config import Config
from ase.constraints import FixAtoms
import glob
import shutil
from ase.io import read,write
#testconfig = Config()
#testconfig.check_calculators()
helpers = CP2KSECTIONS()
NIMAGES = 7
USEPREBEAD = False
if os.path.isfile(os.getcwd()+"/A2B.traj"):
    print("restarting from traj")
    images = io.read(os.getcwd()+"/A2B.traj@-0:")
    images = images[len(images)-NIMAGES:]
    print("traj file found, restarting!",len(images),"images in restart file")
else:
    if USEPREBEAD:
        image_list = glob.glob("IM*alum*.xyz")
        image_list.sort()
        images = []
        for image in image_list:
            images.append(io.read(image))
        neb = NEB(images,climb=True,)
    initial = io.read('start.xyz')
    final = io.read('end.xyz')
    images = [initial]
    images += [initial.copy() for i in range(NIMAGES-2)]
    images += [final]
    neb = NEB(images, climb=False,)
    neb.interpolate()


NIMAGES = len(images)
calcs = []
freeze = [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27, 40, 41, 42, 43, 44, 45, 46, 47, 60,
 61, 62, 63, 64, 65, 66, 67, 80, 81, 82, 83, 84, 85, 86, 87, 100, 101, 102, 103, 104, 105, 106,
 107, 119, 120, 121, 122, 123, 124, 125, 126, 139, 140, 141, 142, 143, 144, 145, 146, 159, 160,
 161, 162, 163, 164, 165, 166, 179, 180, 181, 182, 183, 184, 185, 186, 199, 200, 201, 202, 203,
 204, 205, 206, 218, 219, 220, 221, 222, 223, 224, 225, 238, 239, 240, 241, 242, 243, 244, 245,
 258, 259, 260, 261, 262, 263, 264, 265, 278, 279, 280, 281, 282, 283, 284, 285, 297, 298, 299,
 300, 301, 302, 303, 304, 317, 318, 319, 320, 321, 322, 323, 324, 337, 338, 339, 340, 341, 342,
 343, 344, 357, 358, 359, 360, 361, 362, 363, 364, 377, 378, 379, 380, 381, 382, 383, 384, 397,
 398, 399, 400, 401, 402, 403, 404, 417, 418, 419, 420, 421, 422, 423, 424, 437, 438, 439, 440,
 441, 442, 443, 444, 457, 458, 459, 460, 461, 462, 463, 464]
#freeze - manually note them with ase gui.
for image in images:
    image.cell = np.array([19.473530671280287,20.744,30.0])
    image.center()
    image.pbc = np.array([True,True,True])
    calc = CP2K(atoms=image,
                kinds=[helpers.PBE_kinds['H'],
                       helpers.PBE_kinds['Cl'],
                       helpers.PBE_kinds['C'],
                       helpers.PBE_kinds['Ga'],
                       helpers.PBE_kinds['Al'],
                       helpers.PBE_kinds['In'],
                       helpers.PBE_kinds['As'],
                       helpers.PBE_kinds['B'],
                       helpers.PBE_kinds['N'],],
                multiplicity="1",binary=['cp2k'],
                xtb=True, charge="0",#spin of 0 - should be paired!
                cutoff="600",
                          )
    calcs.append(calc)
    image.set_calculator(calc)
    froze = FixAtoms(indices=freeze)#
    image.set_constraint(froze)
    print(calc._default_parameters['calc_id'],calc._id)
#only have to do the ends once.
einit = images[0].get_total_energy()
efinal = images[-1].get_total_energy()
finit = images[0].get_forces()
ffinal = images[-1].get_forces()
write("start-enerforce.xyz",images[0])
write("end-enerforce.xyz",images[-1])
neb = NEB(images,climb=False)

optimizer = MDMin(neb, trajectory='A2B.traj') #mdmin is an optimizer that uses
#use Newtonian dynamics with added friction, to converge to an energy minimum. It is apparently more robust for CI-NEB
optimizer.run(fmax=0.1)
#Rerun after converging to 0.1, to 
neb.climb=True
optimizer.run(fmax=0.067)
