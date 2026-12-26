"""Simulate where filter scatter lands on a flat panel; writes scatter_study.csv.

Point source, square panel and beam, 220 kVp W spectrum and a 0.14 mm Gadox
screen. See PHYSICS_REVIEW.md, "Filter scatter at the detector". Stray signal is
a percentage of the direct (filtered, unscattered) signal, averaged over the part
of the panel that the beam lights.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from run_reference import ATOMIC_MASS, DENSITIES, SYM_TO_Z, energy_bin_widths, parse_stack, source
from apply_filter_and_fluorescence import acceptance_cone_from_geometry, propagate_stack
from ct_physics import attenuation_exponent, detector_response, material_coefficients

HERE = Path(__file__).resolve().parent
EVENTS = 10_000_000
SOURCE_TO_DETECTOR, PANEL, SOURCE_TO_PART = 900.0, 250.0, 200.0  # mm
SCREEN, SCREEN_MM = 'Gadox', 0.14
PART_DIAMETERS_MM = (2, 5, 10, 20, 40)
AT_TUBE, AT_DETECTOR = 50.0, 850.0  # mm from the source
STACKS = ['Al 3', 'Cu 0.5', 'Cu 1', 'Cu 2', 'Mo 0.3', 'Sn 0.25', 'Sn 0.5', 'W 0.1',
          'Al 1 + Cu 0.5', 'Cu 0.5 + Al 1', 'Sn 0.5 + Cu 0.5 + Al 1', 'Al 1 + Cu 0.5 + Sn 0.5']
CASES = ([(stack, AT_TUBE, PANEL) for stack in STACKS]
         + [('Cu 0.5', 200.0, PANEL), ('Cu 0.5', 500.0, PANEL)]
         + [(stack, AT_DETECTOR, PANEL) for stack in ('Cu 0.5', 'Cu 1', 'Sn 0.25', 'W 0.1')]
         + [('Cu 0.5', AT_TUBE, 2 * PANEL)]  # beam twice as wide as the panel
         # Added later, to check the app's beam width and filter distance settings.
         + [('Cu 0.5', AT_TUBE, width) for width in (150.0, 375.0, 1000.0)]
         + [(stack, AT_TUBE, 2 * PANEL) for stack in ('Sn 0.5', 'W 0.1')]
         + [('Cu 0.5', AT_DETECTOR, 2 * PANEL)]
         + [('Cu 0.5', distance, PANEL) for distance in (3.0, 10.0, 20.0)]
         + [('Sn 0.5', 3.0, PANEL), ('Cu 0.5', 3.0, 2 * PANEL)])


class Beam:
    def __init__(self):
        self.energies, self.density = source(220)
        self.photons = self.density * energy_bin_widths(self.energies)
        self.photons /= self.photons.sum()
        mu, mu_en, _ = material_coefficients(SCREEN, self.energies)
        self.deposit = self.energies * mu_en / mu
        self.screen = attenuation_exponent(SCREEN, self.energies, SCREEN_MM)

    def response(self, energies, cosine):
        """Mean deposited energy, with the longer slanted path through the screen."""
        depth = np.interp(energies, self.energies, self.screen) / cosine
        return np.interp(energies, self.energies, self.deposit) * -np.expm1(-depth)

    def direct_signal(self, layers, beam_width, x, y):
        """Direct signal per mm2 and per simulated photon, averaged over points x, y."""
        def cosine(a, b):
            return SOURCE_TO_DETECTOR / np.sqrt(SOURCE_TO_DETECTOR**2 + a**2 + b**2)
        exponent = sum(attenuation_exponent(layer['material'], self.energies, layer['thickness'])
                       for layer in layers)
        grid = np.linspace(-beam_width / 2, beam_width / 2, 401)
        solid_angle = np.mean(cosine(*np.meshgrid(grid, grid))**3) * beam_width**2
        c = cosine(x, y).ravel()[:, None]
        signal = c**3 * self.photons * np.exp(-exponent / c) * self.response(self.energies, c)
        return signal.sum(axis=1).mean() / solid_angle


def simulate(case, seed, beam, folder):
    stack, distance, beam_width = case
    spectrum, config, photons = (folder / f'{seed}.{kind}' for kind in ('spectrum', 'cfg', 'photons'))
    np.savetxt(spectrum, np.column_stack((beam.energies, beam.photons)))
    lines = ['physics livermore', f'events {EVENTS}', f'spectrum {spectrum}', f'photons {photons}',
             f'detector {distance} {SOURCE_TO_DETECTOR} {beam_width}']
    for layer in parse_stack(stack):
        z = SYM_TO_Z[layer['material']]
        lines.append(f"layer {z} {ATOMIC_MASS[z]} {DENSITIES[layer['material']]} {layer['thickness']}")
    config.write_text('\n'.join(lines) + '\n')
    subprocess.run([HERE / 'build' / 'filter_mc', config, folder / f'{seed}.out', '1', str(seed)],
                   check=True, stdout=subprocess.DEVNULL)
    return np.fromfile(photons, np.float32).reshape(-1, 7).astype(float)


def analyze(case, data, beam, attenuation):
    stack, distance, beam_width = case
    layers = parse_stack(stack)
    x0, y0, dx, dy, dz, energy, category = data.T
    gap = SOURCE_TO_DETECTOR - distance - sum(layer['thickness'] for layer in layers)
    x, y = x0 + dx / dz * gap, y0 + dy / dz * gap
    signal = beam.response(energy, dz) / EVENTS
    half = min(PANEL, beam_width) / 2
    on_panel = (np.abs(x) < half) & (np.abs(y) < half)
    grid = np.meshgrid(*[(np.arange(24) + 0.5) / 24] * 2)

    def percent(mask, x_range, y_range, copies):
        """Stray over direct signal in a region that is repeated by symmetry."""
        points = [low + (high - low) * g for (low, high), g in zip((x_range, y_range), grid)]
        area = copies * np.ptp(x_range) * np.ptp(y_range)
        return 100 * signal[mask].sum() / (area * beam.direct_signal(layers, beam_width, *points))

    ax, ay = np.abs(x), np.abs(y)
    row = {'stack': stack, 'filter_from_source_mm': distance, 'beam_width_mm': beam_width}
    everywhere = ((0, half), (0, half), 4)
    row['stray_pct'] = percent(on_panel, *everywhere)
    row['compton_pct'] = percent(on_panel & (category == 1), *everywhere)
    row['rayleigh_pct'] = percent(on_panel & (category == 2), *everywhere)
    row['multiple_pct'] = percent(on_panel & (category == 3), *everywhere)
    row['fluorescence_pct'] = percent(on_panel & (category == 4), *everywhere)
    row['center_pct'] = percent((ax < 25) & (ay < 25), (0, 25), (0, 25), 4)
    row['corner_pct'] = percent(on_panel & (ax > half - 30) & (ay > half - 30),
                                (half - 30, half), (half - 30, half), 4)
    # An opaque disk centred on the line to each pixel. Before the disk, a stray
    # photon is stopped where it crosses the disk plane. For a filter behind the
    # disk, the disk instead stops the direct ray that would have made it.
    if distance < SOURCE_TO_PART:
        travel = SOURCE_TO_PART - distance
        px, py, plane = x0 + dx / dz * travel, y0 + dy / dz * travel, SOURCE_TO_PART
    else:
        px, py, plane = x0, y0, distance
    miss = np.hypot(px - x * plane / SOURCE_TO_DETECTOR, py - y * plane / SOURCE_TO_DETECTOR)
    miss *= SOURCE_TO_PART / plane
    middle = (ax < 30) & (ay < 30)
    for diameter in PART_DIAMETERS_MM:
        row[f'behind_{diameter}mm_pct'] = percent(middle & (miss > diameter / 2), (0, 30), (0, 30), 4)
    cone = acceptance_cone_from_geometry(SOURCE_TO_DETECTOR - distance, beam_width)
    total, fluorescence, scatter = propagate_stack(
        beam.energies, beam.density, layers, attenuation, HERE.parent / 'pyne_edpl', {'beam_angle_deg': cone})
    kernel = detector_response(beam.energies, SCREEN, SCREEN_MM)[1] * energy_bin_widths(beam.energies)
    stray = fluorescence + scatter
    row['app_stray_pct'] = 100 * np.dot(stray, kernel) / np.dot(total - stray, kernel)
    return row


def main():
    beam = Beam()
    attenuation = pd.read_csv(HERE.parent / 'attenuation_coefficients_long.csv')
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(os.cpu_count()) as pool:
        runs = pool.map(lambda item: simulate(item[1], item[0] + 1, beam, Path(folder)), enumerate(CASES))
        rows = [analyze(case, data, beam, attenuation) for case, data in zip(CASES, runs)]
    pd.DataFrame(rows).to_csv(HERE / 'scatter_study.csv', index=False, float_format='%.3f')


if __name__ == '__main__':
    main()
