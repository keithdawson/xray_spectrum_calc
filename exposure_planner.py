"""Scale a known exposure to a different filter stack, distance or current.

A flat field already recorded on the scanner fixes the unknown detector gain,
so only the ratio of two modeled primary signals is needed. Filter secondaries
and scatter are excluded. Both exposures must share tube voltage, detector
gain/binning, and levels must be dark-subtracted.
"""
import re

import numpy as np

from apply_filter_and_fluorescence import DENSITIES, normalize_material
from ct_physics import attenuation_exponent, detector_response
from source_spectrum import generate_spekpy_spectrum
from spectrum_utils import integrate_spectrum


def parse_filter_stack(text):
    """Parse 'Cu 0.25, Al 1' (mm) into filter dictionaries; empty means none."""
    stack = []
    for part in re.split(r'[,;+]', text):
        if not part.strip():
            continue
        match = re.fullmatch(r'([A-Za-z]+)\s*(\d*\.?\d+)\s*(?:mm)?', part.strip())
        material = normalize_material(match[1]) if match else None
        if material not in DENSITIES:
            raise ValueError(f"Cannot read filter '{part.strip()}'. Use a form like 'Cu 0.25, Al 1' (mm).")
        stack.append({'material': material, 'thickness': float(match[2])})
    return stack


def signal_per_mas(filters, distance_mm, *, kvp, th, targ, dk, tube_window, scint_mat, scint_thick):
    """Modeled primary keV/cm2 deposited in the screen per mAs at distance_mm."""
    energies, photons = generate_spekpy_spectrum(kvp, th, targ, dk, 1.0, distance_mm, tube_window)
    exponent = attenuation_exponent('Air', energies, distance_mm)
    for layer in filters:
        exponent = exponent + attenuation_exponent(layer['material'], energies, layer['thickness'])
    _, mean_kernel, _ = detector_response(energies, scint_mat, scint_thick)
    return float(integrate_spectrum(energies, photons * np.exp(-exponent) * mean_kernel))


def plan_exposure(reference, planned, target_level, **source):
    """Return the frame time giving target_level for a planned technique.

    reference: filters, distance_mm, current_ua, frame_ms, level.
    planned: filters, distance_mm, current_ua.
    Levels may be in any linear unit (fraction of full scale, counts).
    """
    for name, value in (('Reference current', reference['current_ua']),
                        ('Reference frame time', reference['frame_ms']),
                        ('Reference level', reference['level']),
                        ('Planned current', planned['current_ua']),
                        ('Target level', target_level)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive.')
    reference_signal = signal_per_mas(reference['filters'], reference['distance_mm'], **source)
    planned_signal = signal_per_mas(planned['filters'], planned['distance_mm'], **source)
    if reference_signal <= 0 or planned_signal <= 0:
        raise ValueError('No signal reaches the detector. Check the filters and scintillator thickness.')
    ratio = planned_signal / reference_signal
    level_per_ms = (reference['level'] / reference['frame_ms']
                    * planned['current_ua'] / reference['current_ua'] * ratio)
    return {
        'signal_ratio': ratio,
        'level_at_reference_time': level_per_ms * reference['frame_ms'],
        'frame_ms': target_level / level_per_ms,
    }
