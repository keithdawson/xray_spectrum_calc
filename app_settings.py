"""Remembered values for the app's input widgets.

Each entry maps a Streamlit widget key to (default, rule). A rule is a
(minimum, maximum) pair for numbers, a list of choices, or None for free text
and checkboxes. Saved values that break their rule fall back to the default.
"""
import json
import math
from pathlib import Path

from ct_materials import CT_MATERIALS, SCINTILLATORS
from source_spectrum import ANODE_KVP_RANGE

SETTINGS_FILE = '.app_settings.json'
TUBE_WINDOWS = ['Beryllium (2mm)', 'Aluminum (1mm)', 'None']
BIN_WIDTHS = [0.1, 0.2, 0.5]
INF = math.inf

SETTINGS = {
    # X-ray source
    'anode': ('W', list(ANODE_KVP_RANGE)),
    'kvp': (220.0, (20.0, 300.0)),
    'current_ua': (1000.0, (1.0, INF)),
    'distance_mm': (200.0, (1.0, INF)),
    'anode_angle': (22.0, (5.0, 30.0)),
    'tube_window': ('Aluminum (1mm)', TUBE_WINDOWS),
    'bin_kev': (0.1, BIN_WIDTHS),
    # Sample and detector
    'mat_a': ('FR4', CT_MATERIALS),
    'thick_a': (1.0, (0.0, INF)),
    'mat_b': ('Cu', CT_MATERIALS),
    'thick_b': (0.035, (0.0, INF)),
    'scint_mat': ('Gadox', SCINTILLATORS),
    'scint_thick': (0.14, (0.0, INF)),
    # Beam and distances, which set the stray-radiation cone
    'source_to_det_mm': (900.0, (2.0, INF)),
    'source_to_filter_mm': (3.0, (0.1, INF)),
    'beam_width_mm': (250.0, (1.0, INF)),
    'det_width_mm': (250.0, (1.0, INF)),
    'manual_cone': (False, None),
    'cone_deg': (30.0, (1.0, 180.0)),
    # Contrast tab and contrast optimizer
    'contrast_through_board': (True, None),
    'opt_board_mat': ('FR4', CT_MATERIALS),
    'opt_board_thick': (1.6, (0.0, INF)),
    'opt_dense_mat': ('Leaded Solder', CT_MATERIALS),
    'opt_dense_thick': (0.5, (0.0, INF)),
    'opt_path_mult': (3.0, (1.0, INF)),
    'opt_time_limit': (5.0, (1.0, 100.0)),
    'opt_custom': ('', None),
    'opt_add_layer': (False, None),
    'opt_fog': (False, None),
    # Fluorescence optimizer
    'fluor_scatter': (False, None),
    # Hardening optimizer
    'harden_threshold': (57.0, (5.0, 299.0)),
    'harden_max_thick': (2.0, (0.1, 10.0)),
    'harden_enabled_only': (False, None),
    # Exposure planner
    'exp_ref_filters': ('Cu 0.5, Al 1', None),
    'exp_ref_distance': (800.0, (1.0, INF)),
    'exp_ref_current': (100.0, (0.1, INF)),
    'exp_ref_frame': (333.0, (0.1, INF)),
    'exp_ref_level': (0.7, (0.001, 1.0)),
    'exp_new_distance': (800.0, (1.0, INF)),
    'exp_new_current': (100.0, (0.1, INF)),
    'exp_target_level': (0.7, (0.001, 1.0)),
}
DEFAULTS = {key: default for key, (default, _) in SETTINGS.items()}


def clean_setting(key, value):
    """Return value if it is usable for this key, otherwise the default."""
    default, rule = SETTINGS[key]
    if isinstance(rule, list):
        return value if value in rule else default
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        return float(value) if math.isfinite(value) and rule[0] <= value <= rule[1] else default
    return value if isinstance(value, type(default)) else default


def load_settings(path=SETTINGS_FILE):
    try:
        saved = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    return {key: clean_setting(key, saved.get(key, default)) for key, default in DEFAULTS.items()}


def save_settings(values, path=SETTINGS_FILE):
    try:
        Path(path).write_text(json.dumps(values, indent=1), encoding='utf-8')
    except OSError:
        pass  # A read-only folder only costs the user their remembered values.
