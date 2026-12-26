"""Simulate scatter from a scanned circuit board; writes part_study.csv.

Compares filters before the part (at the tube) and after it (at the detector).
Point source, 250 mm square panel at 900 mm, part at 200 or 600 mm, 220 kVp W spectrum,
0.14 mm Gadox screen. See PHYSICS_REVIEW.md, "Scatter from the scanned part".
Direct signal is calculated along each ray; everything else is simulated.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from run_reference import ATOMIC_MASS, SYM_TO_Z
from scatter_study import PANEL, SOURCE_TO_DETECTOR, SOURCE_TO_PART, Beam
from ct_materials import MATERIAL_DEFINITIONS
from ct_physics import attenuation_exponent, material_coefficients

HERE = Path(__file__).resolve().parent
EVENTS = 40_000_000
# (material, distance from the source in mm, thickness in mm)
TUBE = [('Cu', 50.0, 0.5)]
FILTERS = {
    'Cu 0.5 at tube': TUBE,
    'Cu 0.5 at detector': [('Cu', 850.0, 0.5)],
    'Cu 0.5 at tube + Cu 0.5 at detector': TUBE + [('Cu', 850.0, 0.5)],
    'Cu 0.5 at tube + Cu 0.5 on detector': TUBE + [('Cu', 895.0, 0.5)],
    'Cu 1 at tube': [('Cu', 50.0, 1.0)],
    'Cu 0.5 at tube + Sn 0.25 at detector': TUBE + [('Sn', 850.0, 0.25)],
    'Sn 0.25 + Cu 0.5 at tube': [('Sn', 49.0, 0.25), ('Cu', 50.0, 0.5)],
    'Cu 0.5 closer to tube (10 mm)': [('Cu', 10.0, 0.5)],
}
# rotation (deg) and distance of the board from the source (mm)
VIEWS = {'flat': (0.0, SOURCE_TO_PART), 'edge-on': (90.0, SOURCE_TO_PART), 'flat, near panel': (0.0, 600.0)}

# A 50 x 50 x 1.6 mm board. Two 0.07 mm copper sheets stand in for four layers.
SOLDER = 'Leaded Solder'
BOXES = [  # material, center, size (mm), in the board's own axes
    ('FR4', (0, 0, 0), (50, 50, 1.6)),
    ('Cu', (0, 0, 0.835), (50, 50, 0.07)), ('Cu', (0, 0, -0.835), (50, 50, 0.07)),
    (SOLDER, (10, 10, 1.87), (5, 5, 2)), ('Cu', (10, -10, 2.37), (10, 10, 3)),
]
BALL_RADIUS = 0.25
BALLS = [(x - 10.0, y, 1.12) for x in np.arange(-7, 8) for y in np.arange(-7, 8)]
# name: point in the board's axes, half-size (mm) on the panel over which scatter
# is averaged, and the material of a small detail to look for at that point
SPOTS = {
    'flat': {
        'open field': ((-26.5, 0, 0), (2.5, 60), None),
        'bare board': ((0, 18, 0), (10, 10), 'FR4'),
        'solder ball': ((-10, 0, 1.12), (15, 15), SOLDER),
        'solder block': ((10, 10, 1.87), (7, 7), SOLDER),
        'copper block': ((10, -10, 2.37), (12, 12), 'Cu'),
    },
    'flat, near panel': {
        'open field': ((-32, 0, 0), (8, 60), None),
        'bare board': ((0, 18, 0), (10, 6), 'FR4'),
        'solder ball': ((-10, 0, 1.12), (9, 9), SOLDER),
        'solder block': ((10, 10, 1.87), (2.7, 2.7), SOLDER),
        'copper block': ((10, -10, 2.37), (5.5, 5.5), 'Cu'),
    },
    'edge-on': {
        'open field': ((0, 0, -20), (10, 60), None),
        'board core': ((0, 0, 0), (2.5, 60), 'FR4'),
        'solder ball': ((-10, 0, 1.12), (0.8, 30), SOLDER),
        'solder block': ((10, 10, 1.87), (2.5, 7), SOLDER),
        'copper block': ((10, -10, 2.37), (4, 12), 'Cu'),
    },
}
DETAIL_MM = 0.1
_X, _Y = np.meshgrid(*[np.linspace(-PANEL / 2, PANEL / 2, 401)] * 2)
SOLID_ANGLE = np.mean((1 + (_X**2 + _Y**2) / SOURCE_TO_DETECTOR**2)**-1.5) * PANEL**2


def turn(points, degrees):
    """Rotate about y, as part_mc.cc does."""
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.stack((c * x + s * z, y, c * z - s * x), axis=-1)


def panel_point(point, view):
    degrees, distance = VIEWS[view]
    x, y, z = turn(point, degrees)
    return np.array((x, y)) * SOURCE_TO_DETECTOR / (distance + z)


def paths(pixel, view):
    """Length in mm through each material along the direct ray to a panel point."""
    degrees, distance = VIEWS[view]
    end = np.array((pixel[0], pixel[1], SOURCE_TO_DETECTOR))
    length = np.linalg.norm(end)
    origin = turn((0, 0, -distance), -degrees)
    ray = turn(end / length, -degrees)
    ray = np.where(np.abs(ray) < 1e-12, 1e-12, ray)
    found = {}
    for material, center, size in BOXES:
        near = (np.array(center) - np.array(size) / 2 - origin) / ray
        far = (np.array(center) + np.array(size) / 2 - origin) / ray
        inside = np.maximum(near, far).min() - np.minimum(near, far).max()
        found[material] = found.get(material, 0.0) + max(0.0, inside)
    offset = np.array(BALLS) - origin
    closest = np.sum(offset**2, axis=1) - (offset @ ray)**2
    found[SOLDER] += 2 * np.sqrt(np.maximum(0.0, BALL_RADIUS**2 - closest)).sum()
    return found


def simulate(filters, view, seed, beam, folder, physics='livermore', events=EVENTS):
    degrees, distance = VIEWS[view]
    spectrum, config, output = (folder / f'{seed}.{kind}' for kind in ('spectrum', 'cfg', 'out'))
    np.savetxt(spectrum, np.column_stack((beam.energies, beam.photons)))
    lines = [f'physics {physics}', f'events {events}', f'spectrum {spectrum}',
             f'panel {SOURCE_TO_DETECTOR} {PANEL}', f'part {distance} {degrees}']
    for material in {box[0] for box in BOXES} | {layer[0] for layer in filters}:
        density = material_coefficients(material, [100.0])[2]
        parts = (MATERIAL_DEFINITIONS[material][1] if material in MATERIAL_DEFINITIONS
                 else {SYM_TO_Z[material]: 1.0})
        # The nominal FR4 fractions carry rounding, and Geant4 needs a sum of one.
        total = sum(parts.values())
        elements = ' '.join(f'{z} {ATOMIC_MASS.get(z, 1.008)} {share / total}' for z, share in parts.items())
        lines.append(f"material {material.replace(' ', '')} {density} {len(parts)} {elements}")
    lines += [f'filter {material} {front} {thickness}' for material, front, thickness in filters]
    for material, center, size in BOXES:
        lines.append(' '.join(map(str, ('box', material.replace(' ', ''), *center, *size))))
    lines += [' '.join(map(str, ('ball', SOLDER.replace(' ', ''), *ball, BALL_RADIUS))) for ball in BALLS]
    config.write_text('\n'.join(lines) + '\n')
    subprocess.run([HERE / 'build' / 'part_mc', config, output, str(seed)], check=True, stdout=subprocess.DEVNULL)
    return (np.fromfile(output, np.float32).reshape(-1, 5).astype(float),
            np.fromfile(f'{output}.direct', np.int32).reshape(125, 125), events)


def direct_rate(beam, filters, pixel, view):
    """Direct photons per mm2 and energy bin per simulated photon, and their mean signal."""
    slant = np.hypot(SOURCE_TO_DETECTOR, np.hypot(*pixel)) / SOURCE_TO_DETECTOR
    exponent = sum(attenuation_exponent(m, beam.energies, t) for m, _, t in filters) * slant
    for material, length in paths(pixel, view).items():
        exponent = exponent + attenuation_exponent(material, beam.energies, length)
    return beam.photons * np.exp(-exponent) * slant**-3 / SOLID_ANGLE, slant


def analyze(name, view, result, beam, physics='livermore'):
    data, _, events = result
    filters = FILTERS[name]
    x, y, cosine, energy, origin = data.T
    # Signal variance counts each stopped photon's deposited energy squared.
    deposit = np.interp(energy, beam.energies, beam.deposit)
    signal = beam.response(energy, cosine)
    rows = []
    for spot, (point, half, detail) in SPOTS[view].items():
        px, py = panel_point(point, view)
        near = (np.abs(x - px) < half[0]) & (np.abs(y - py) < half[1])
        area = 4 * half[0] * half[1] * events
        rate, slant = direct_rate(beam, filters, (px, py), view)
        kernel = beam.response(beam.energies, 1 / slant)
        direct = np.dot(rate, kernel)
        stray = [signal[near & (origin == k)].sum() / area for k in (1, 2, 3)]
        variance = (np.dot(rate, kernel * beam.deposit) + (signal * deposit)[near].sum() / area)
        row = {'physics': physics, 'view': view, 'filters': name, 'spot': spot, 'direct': direct,
               'tube_filter_stray': stray[0], 'part_scatter': stray[1], 'detector_filter_stray': stray[2],
               'stray_photons': int(near.sum()), 'variance': variance}
        if detail:
            change = -np.expm1(-attenuation_exponent(detail, beam.energies, DETAIL_MM))
            row['detail_signal'] = np.dot(rate * change, kernel)
        rows.append(row)
    return rows


def main():
    beam = Beam()
    closer = 'Cu 0.5 closer to tube (10 mm)'
    cases = [(name, view, 'livermore') for view in VIEWS for name in FILTERS if name != closer]
    cases += [(name, view, 'penelope') for view in VIEWS
              for name in ('Cu 0.5 at tube', 'Cu 0.5 at tube + Cu 0.5 at detector')]
    cases += [(closer, view, 'livermore') for view in VIEWS]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(os.cpu_count()) as pool:
        runs = pool.map(lambda item: simulate(FILTERS[item[1][0]], item[1][1], item[0] + 1, beam,
                                              Path(folder), item[1][2]), enumerate(cases))
        rows = [row for (name, view, physics), result in zip(cases, runs)
                for row in analyze(name, view, result, beam, physics)]
    pd.DataFrame(rows).to_csv(HERE / 'part_study.csv', index=False, float_format='%.6g')


if __name__ == '__main__':
    main()
