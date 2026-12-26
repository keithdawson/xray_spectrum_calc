"""Run the Geant4 cases and write geant4_reference.csv (see README.md)."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from apply_filter_and_fluorescence import ATOMIC_MASS, DENSITIES, SYM_TO_Z  # noqa: E402
from fluorescence_k_data import FLUOR_K  # noqa: E402
from source_spectrum import generate_spekpy_spectrum  # noqa: E402
from spectrum_utils import energy_bin_widths  # noqa: E402

EVENTS = 10_000_000
CONES_DEG = (30, 180)
# (kVp, "material thickness_mm" layers from the source side, Geant4 physics list)
CASES = [
    (220, 'Cu 0.5', 'livermore'), (220, 'Cu 1', 'livermore'),
    (220, 'Mo 0.1', 'livermore'), (220, 'Mo 0.5', 'livermore'),
    (220, 'Ag 0.1', 'livermore'), (220, 'Sn 0.5', 'livermore'),
    (220, 'Gd 0.1', 'livermore'), (220, 'W 0.1', 'livermore'),
    (220, 'W 0.3', 'livermore'), (220, 'Pb 0.25', 'livermore'),
    (100, 'Mo 0.05', 'livermore'), (100, 'Sn 0.25', 'livermore'),
    (160, 'Zr 0.3', 'penelope'), (220, 'Sn 0.4', 'penelope'), (220, 'W 0.2', 'penelope'),
    (220, 'Al 1 + Cu 0.5', 'livermore'), (220, 'W 0.1 + Cu 0.25 + Al 1', 'livermore'),
]


def source(kvp):
    return generate_spekpy_spectrum(kvp, 22.0, 'W', 0.1, 1.0, 1000.0, 'Aluminum (1mm)')


def parse_stack(text):
    layers = [layer.split() for layer in text.split(' + ')]
    return [{'material': material, 'thickness': float(thickness)} for material, thickness in layers]


def run_case(case, seed, spectrum, workdir):
    kvp, stack, physics = case
    energies, density = spectrum
    spectrum_file = workdir / f'{seed}.spectrum'
    np.savetxt(spectrum_file, np.column_stack((energies, density * energy_bin_widths(energies))))
    lines = [f'physics {physics}', f'events {EVENTS}', f'spectrum {spectrum_file}']
    layers = parse_stack(stack)
    for layer in layers:
        z = SYM_TO_Z[layer['material']]
        lines.append(f"layer {z} {ATOMIC_MASS[z]} {DENSITIES[layer['material']]} {layer['thickness']}")
    config, output = workdir / f'{seed}.cfg', workdir / f'{seed}.out'
    config.write_text('\n'.join(lines) + '\n')
    subprocess.run([HERE / 'build' / 'filter_mc', config, output, '1', str(seed)],
                   check=True, stdout=subprocess.DEVNULL)
    tally = pd.read_csv(output, sep=' ')
    # Leave out L lines, which the app does not model.
    lines_kev = [FLUOR_K[SYM_TO_Z[layer['material']]]['Ka'] for layer in layers
                 if SYM_TO_Z[layer['material']] >= 20]
    lowest_line = 0.95 * min(lines_kev)
    rows = []
    for cone in CONES_DEG:
        inside = tally[tally.angle_deg < cone / 2]

        def count(categories, minimum=0.0):
            return int(inside[inside.category.isin(categories) & (inside.E_keV > minimum)]['count'].sum())

        rows.append({'kvp': kvp, 'stack': stack, 'physics': physics, 'cone_deg': cone, 'photons': EVENTS,
                     'primary': count([0]), 'fluorescence': count([4], lowest_line), 'scatter': count([1, 2, 3])})
    return rows


def main():
    spectra = {kvp: source(kvp) for kvp in {case[0] for case in CASES}}
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(os.cpu_count()) as pool:
        results = pool.map(lambda item: run_case(item[1], item[0] + 1, spectra[item[1][0]], Path(folder)),
                           enumerate(CASES))
        rows = [row for case_rows in results for row in case_rows]
    pd.DataFrame(rows).to_csv(HERE / 'geant4_reference.csv', index=False)


if __name__ == '__main__':
    main()
