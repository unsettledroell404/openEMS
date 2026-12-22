# -*- coding: utf-8 -*-
"""
 Edge Correction Test: the impedance of thin striplines

 A single strip and a pair of strips (even and odd mode) between two PEC
 planes, with the mesh lines on the edges of the metal, four cells across a
 strip and two or three in the gap. The impedance of all three is known exactly
 (S. B. Cohn, "Characteristic Impedance of the Shielded-Strip Transmission
 Line", 1954 and "Shielded Coupled-Strip Transmission Line", 1955).

 Pass criteria, relative to the exact impedance:
   with EdgeCorrection:    < 1.5 %
   without:                > 4 %, the error the correction is for

 (c) 2026 Roel Budé

"""

import os, tempfile
import numpy as np

from CSXCAD  import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0

unit   = 1e-6  # drawing unit in um
width  = 500
height = 500   # distance from the strip to each ground plane
gap    = 200
epr    = 3.66
f_max  = 10e9

def K(k):
    """ complete elliptic integral of the first kind, by the arithmetic-geometric mean """
    a, b = 1.0, np.sqrt(1-k**2)
    for n in range(40):
        a, b = (a+b)/2, np.sqrt(a*b)
    return np.pi/2/a

def exact(mode):
    k = np.tanh(np.pi*width/4/height)
    if mode=='even':
        k *= np.tanh(np.pi*(width+gap)/4/height)
    elif mode=='odd':
        k /= np.tanh(np.pi*(width+gap)/4/height)
    return 4e-7*np.pi*C0/4/np.sqrt(epr) * K(np.sqrt(1-k**2))/K(k)

def simulate(mode, correction):
    FDTD = openEMS(EndCriteria=1e-4, EdgeCorrection=correction)
    FDTD.SetGaussExcite(f_max*0.55, f_max*0.4)
    # the pair: one half of it, the symmetry plane is a magnetic (even) or electric wall (odd mode)
    FDTD.SetBoundaryCond(['PML_8', 'PML_8', 'PEC' if mode=='odd' else 'PMC', 'PMC', 'PEC', 'PEC'])

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(unit)

    inner = -width/2 if mode=='single' else gap/2
    outer = inner + width
    x = np.linspace(-10000, 10000, 61)
    side = outer + height/4*np.arange(1, 21)
    if mode=='single':
        y = np.concatenate([-side, np.linspace(inner, outer, 5), side])
    else:
        # an electric wall is on the first mesh line, a magnetic one in the middle of the first cell
        wall = [0] if mode=='odd' else [-gap/6, gap/6]
        y = np.concatenate([wall, np.linspace(inner, outer, 5), side])
    mesh.SetLines('x', x)
    mesh.SetLines('y', y)
    mesh.SetLines('z', np.linspace(-height, height, 9))

    substrate = CSX.AddMaterial('substrate', epsilon=epr)
    substrate.AddBox([x[0], min(y), -height], [x[-1], max(y), height])
    pec = CSX.AddMetal('PEC')
    port = FDTD.AddStripLinePort(1, pec, [x[0], inner, 0], [x[-1], outer, 0], 'x', 'z', height, excite=1, priority=10,
                                 FeedShift=x[12]-x[0], MeasPlaneShift=x[30]-x[0])

    Sim_Path = os.path.join(tempfile.gettempdir(), 'Stripline_Edge_Correction_{}_{}'.format(mode, correction))
    FDTD.Run(Sim_Path, cleanup=True, exact_endcriteria=True)
    f = np.linspace(2e9, 5e9, 101)
    port.CalcPort(Sim_Path, f)
    return np.mean(np.real(port.Z_ref))

errors = {}
for mode in ['single', 'even', 'odd']:
    Z = exact(mode)
    errors[mode] = [100*(simulate(mode, correction)/Z-1) for correction in (True, False)]

for mode, (on, off) in errors.items():
    print(f'{mode:6s}: exact {exact(mode):6.2f} Ohm, error with the correction {on:+5.2f} %, without {off:+6.2f} %')
for mode, (on, off) in errors.items():
    assert abs(on) < 1.5, f'FAIL: {mode}: {on:+.2f} % with the correction, expected within 1.5 %'
    assert abs(off) > 4, f'FAIL: {mode}: {off:+.2f} % without the correction, expected more than 4 %'

print('PASS')
