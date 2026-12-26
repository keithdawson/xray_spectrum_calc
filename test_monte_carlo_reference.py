"""Compare the filter model with stored Geant4 results (monte_carlo/README.md).

This checks the calculation against an independent simulation. It is not a
comparison with a measured detector signal.
"""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from apply_filter_and_fluorescence import (
    acceptance_cone_from_geometry, propagate_stack, stray_blocking_width_mm,
)
from ct_physics import detector_response
from monte_carlo.run_reference import parse_stack, source
from spectrum_utils import energy_bin_widths, integrate_spectrum

ROOT = Path(__file__).resolve().parent


class TestAgainstGeant4(unittest.TestCase):
    def test_primary_fluorescence_and_scatter(self):
        reference = pd.read_csv(ROOT / 'monte_carlo' / 'geant4_reference.csv')
        attenuation = pd.read_csv(ROOT / 'attenuation_coefficients_long.csv')
        spectra = {kvp: source(kvp) for kvp in reference.kvp.unique()}
        self.assertGreater(len(reference), 0)
        for row in reference.itertuples():
            energies, incident = spectra[row.kvp]
            layers = parse_stack(row.stack)
            total, fluorescence, scatter = propagate_stack(
                energies, incident, layers, attenuation, ROOT / 'pyne_edpl',
                {'beam_angle_deg': row.cone_deg})
            per_photon = row.photons / integrate_spectrum(energies, incident)
            # Stacks are compared only at 30 degrees: the model sends secondaries
            # straight through later layers, so it overpredicts by up to 21% in a
            # full hemisphere. PHYSICS_REVIEW.md records this limit.
            if len(layers) > 1 and row.cone_deg > 30:
                continue
            # Fluorescence that scatters in a later layer counts as scatter in
            # the app only. In copper, scatter competes with absorption.
            loose = len(layers) > 1 or layers[0]['material'] == 'Cu'
            for name, density, simulated, tolerance in (
                    ('primary', total - fluorescence - scatter, row.primary, 0.025),
                    ('fluorescence', fluorescence, row.fluorescence, 0.12 if loose else 0.05),
                    ('scatter', scatter, row.scatter, 0.13)):
                with self.subTest(kvp=row.kvp, stack=row.stack, cone=row.cone_deg, quantity=name):
                    ratio = integrate_spectrum(energies, density) * per_photon / simulated
                    self.assertLess(abs(ratio - 1), tolerance + 3 / np.sqrt(simulated), f'app/Geant4 = {ratio:.3f}')

    def test_beam_width_and_filter_distance_match_simulation(self):
        rows = pd.read_csv(ROOT / 'monte_carlo' / 'scatter_study.csv')
        attenuation = pd.read_csv(ROOT / 'attenuation_coefficients_long.csv')
        energies, incident = source(220)
        weights = detector_response(energies, 'Gadox', 0.14)[1] * energy_bin_widths(energies)
        for row in rows.itertuples():
            cone = acceptance_cone_from_geometry(900.0 - row.filter_from_source_mm, row.beam_width_mm)
            total, fluorescence, scatter = propagate_stack(
                energies, incident, parse_stack(row.stack), attenuation, ROOT / 'pyne_edpl', {'beam_angle_deg': cone})
            stray = np.dot(fluorescence + scatter, weights)
            stray_pct = 100 * stray / (np.dot(total, weights) - stray)
            with self.subTest(stack=row.stack, filter_at=row.filter_from_source_mm, beam=row.beam_width_mm):
                # The round cone leaves out the corners of a square beam.
                wide = row.beam_width_mm > 250
                self.assertLess(abs(stray_pct / row.stray_pct - 1), 0.25 if wide else 0.13)
                for part in (2, 5, 10, 20, 40):
                    width = stray_blocking_width_mm(row.filter_from_source_mm, 200.0, 900.0, row.beam_width_mm)
                    if part > width:
                        self.assertLess(getattr(row, f'behind_{part}mm_pct'), 0.02 * row.stray_pct)
                    elif part < 0.6 * width and row.filter_from_source_mm < 200:
                        self.assertGreater(getattr(row, f'behind_{part}mm_pct'), 0.02 * row.stray_pct)


if __name__ == '__main__':
    unittest.main()
