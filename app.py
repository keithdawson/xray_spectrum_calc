import hashlib
import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ct_optimizer
import ct_physics
from app_settings import (
    BIN_WIDTHS, DEFAULTS, SETTINGS, TUBE_WINDOWS, load_settings, save_settings,
)
from apply_filter_and_fluorescence import (
    DENSITIES,
    PRACTICAL_FILTER_MATERIALS,
    SYM_TO_Z,
    acceptance_cone_from_geometry,
    normalize_material,
    propagate_stack,
    stray_blocking_width_mm,
)
from bundled_data import DEFAULT_SPECTRA
from ct_materials import CT_MATERIALS, SCINTILLATORS
from emission_optimizer import run_emission_optimizer
from exposure_planner import parse_filter_stack, plan_exposure
from source_spectrum import ANODE_KVP_RANGE, generate_spekpy_spectrum, spectrum_normalization
from spectrum_utils import energy_bin_widths

FILTERS_FILE = '.last_filters.json'
MATERIALS_FILE = '.material_settings.json'
DEFAULT_ENABLED_MATERIALS = ['Al', 'Fe', 'Cu', 'Mo', 'Ag', 'Sn', 'W', 'Au', 'Pb']
EDPL_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pyne_edpl')
GENERATE, UPLOAD = 'Generate from tube settings', 'Upload a CSV file'
KEV_TO_JOULE = 1.60218e-16
# Validated colorblind-safe order; the comparison and input curves are also dashed.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES_COLORS = [
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GRAY = '#8a8a8a'
# Smallest relative drop in stray radiation worth suggesting a new filter order for.
WORTHWHILE_CUT = 0.03
# More curves than this are unreadable; the tables always list every material.
MAX_CURVES = 5

st.set_page_config(page_title='X-ray Spectrum Calculator', page_icon='⚛️', layout='wide',
                   initial_sidebar_state=440)
state = st.session_state


# --- Saved state -----------------------------------------------------------

def read_json_list(path):
    try:
        with open(path, 'r') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def write_json(path, data):
    try:
        with open(path, 'w') as f:
            json.dump(data, f)
    except OSError:
        pass


def load_filters():
    filters = []
    for item in read_json_list(FILTERS_FILE):
        try:
            filters.append({'material': normalize_material(item['material']),
                            'thickness': max(0.0, float(item.get('thickness', 0.0)))})
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return filters


def init_state():
    if 'filters' not in state:
        state.filters = load_filters()
    if 'enabled_materials' not in state:
        saved = [m for m in read_json_list(MATERIALS_FILE) if m in PRACTICAL_FILTER_MATERIALS]
        state.enabled_materials = saved or DEFAULT_ENABLED_MATERIALS.copy()
    if 'saved_settings' not in state:
        state.saved_settings = load_settings()
    for key, value in state.saved_settings.items():
        # Streamlit forgets widgets that were hidden on the last run.
        if key not in state:
            state[key] = value
    for key in ('current', 'previous', 'pinned', 'undo_filters',
                'contrast_opt', 'fluor_opt', 'harden_opt'):
        if key not in state:
            state[key] = None


def remember_settings():
    values = {key: state[key] if key in state else state.saved_settings[key] for key in SETTINGS}
    if values != state.saved_settings:
        state.saved_settings = values
        save_settings(values)


def reset_settings():
    for key, value in DEFAULTS.items():
        state[key] = value


# --- Filter stack ----------------------------------------------------------

def describe_stack(filters, empty='no filter'):
    return ' → '.join(f"{f['material']} {f['thickness']:g} mm" for f in filters) or empty


def set_filters(filters, undoable=True):
    """Replace the stack and refresh its widgets. Call before they are drawn."""
    if undoable:
        state.undo_filters = [f.copy() for f in state.filters]
    state.filters = [f.copy() for f in filters]
    for key in list(state.keys()):
        if key.startswith(('mat_sel_', 'thick_layer_')):
            del state[key]
    write_json(FILTERS_FILE, state.filters)


def edit_layer(index):
    material = normalize_material(state[f'mat_sel_{index}'] or '')
    state.filters[index] = {'material': material or state.filters[index]['material'],
                            'thickness': float(state[f'thick_layer_{index}'])}
    state[f'mat_sel_{index}'] = state.filters[index]['material']
    write_json(FILTERS_FILE, state.filters)


def add_layer():
    last = state.filters[-1] if state.filters else {'material': 'Cu', 'thickness': 0.25}
    set_filters(state.filters + [last])


def remove_layer(index):
    set_filters(state.filters[:index] + state.filters[index + 1:])


def heaviest_first(filters):
    """Order layers so that each one's fluorescence can be absorbed by those after it."""
    return sorted(filters, key=lambda f: -SYM_TO_Z.get(f['material'], 0))


def move_layer(index, step):
    filters = state.filters.copy()
    filters[index], filters[index + step] = filters[index + step], filters[index]
    set_filters(filters)


def undo_filters():
    set_filters(state.undo_filters)


def update_enabled_materials():
    chosen = [m for m in PRACTICAL_FILTER_MATERIALS if state.get(f'mat_enable_{m}')]
    state.enabled_materials = chosen or DEFAULT_ENABLED_MATERIALS.copy()
    write_json(MATERIALS_FILE, state.enabled_materials)


def choose_materials(materials):
    for m in PRACTICAL_FILTER_MATERIALS:
        state[f'mat_enable_{m}'] = m in materials
    update_enabled_materials()


# --- Formatting ------------------------------------------------------------

def format_si(value, unit):
    if value == 0:
        return f'0 {unit}'
    for scale, prefix in ((1.0, ''), (1e-3, 'm'), (1e-6, 'µ'), (1e-9, 'n'), (1e-12, 'p')):
        if abs(value) >= scale:
            return f'{value / scale:.3g} {prefix}{unit}'
    return f'{value:.2e} {unit}'


def format_count(value):
    if value == 0 or 0.01 <= abs(value) < 1e4:
        return f'{value:#.3g}'.rstrip('.')
    mantissa, exponent = f'{value:.2e}'.split('e')
    return f"{mantissa}×10{str(int(exponent)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def percent_change(new, old):
    return f'{(new - old) / old:+.1%}' if old and np.isfinite(old) else None


def rebin(energies, density, bin_kev):
    """Area-preserving rebinning for display only."""
    energies = np.asarray(energies, dtype=float)
    density = np.asarray(density, dtype=float)
    if bin_kev == 'Native' or np.median(energy_bin_widths(energies)) >= bin_kev:
        return energies, density
    edges = np.arange(energies.min() - 1e-9, energies.max() + bin_kev, bin_kev)
    integral, _ = np.histogram(energies, bins=edges, weights=density * energy_bin_widths(energies))
    return 0.5 * (edges[:-1] + edges[1:]), integral / bin_kev


def line(x, y, name, color, dash=None, **kwargs):
    return go.Scatter(x=x, y=y, name=name, mode='lines',
                      line=dict(color=color, width=2, dash=dash), **kwargs)


def style_chart(fig, x_title, y_title, height=440, **layout):
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title, height=height,
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
                      margin=dict(l=0, r=0, t=40, b=0), **layout)
    return fig


# --- Calculation -----------------------------------------------------------

cached_spectrum = st.cache_data(max_entries=64, show_spinner='Generating the tube spectrum...')(
    generate_spekpy_spectrum)
cached_plan = st.cache_data(max_entries=64, show_spinner='Estimating the exposure...')(plan_exposure)


def read_spectrum_csv(content):
    """Return energies, photon density and normalization from CSV text."""
    frame = pd.read_csv(io.StringIO(content))
    normalization = spectrum_normalization(frame)
    frame = frame.rename(columns={'Energy_keV': 'Energy_KeV'} if 'Energy_KeV' not in frame else {})
    if 'Photons_per_s' not in frame:
        frame = frame.rename(columns={'Relative_Intensity': 'Photons_per_s'})
    if 'Energy_KeV' not in frame or 'Photons_per_s' not in frame:
        raise ValueError('The CSV needs an Energy_KeV column and a Photons_per_s or Relative_Intensity column.')
    energies, photons = ct_physics.validate_spectrum(frame['Energy_KeV'], frame['Photons_per_s'])
    return energies, photons, normalization


def summarize(energies, total, fluorescence, scatter, input_photons):
    energy_weights = energy_bin_widths(energies) * energies
    energy_out = float(np.dot(total, energy_weights))
    photons_out = float(np.dot(total, energy_bin_widths(energies)))
    energy_in = float(np.dot(input_photons, energy_weights))
    fluorescence_energy = float(np.dot(fluorescence, energy_weights))
    scatter_energy = float(np.dot(scatter, energy_weights))
    return {
        'energy': energy_out,
        'photons': photons_out,
        'mean_kev': energy_out / photons_out if photons_out > 0 else 0.0,
        'kept': energy_out / energy_in if energy_in > 0 else 0.0,
        'fluorescence': fluorescence_energy,
        'scatter': scatter_energy,
        'fluorescence_share': fluorescence_energy / energy_out if energy_out > 0 else 0.0,
        'scatter_share': scatter_energy / energy_out if energy_out > 0 else 0.0,
    }


def stray_signal(energies, total, stray, scint_mat, scint_thick):
    """Detector signal from filter stray radiation over the direct signal, in the open beam."""
    weights = ct_physics.detector_response(energies, scint_mat, scint_thick)[1] * energy_bin_widths(energies)
    direct = float(np.dot(total - stray, weights))
    return float(np.dot(stray, weights)) / direct if direct > 0 else 0.0


def result_stray_signal(result):
    return stray_signal(result['energies'], result['total'], result['fluorescence'] + result['scatter'],
                        state.scint_mat, state.scint_thick)


@st.cache_data(max_entries=256, show_spinner=False)
def alternative_stray_signal(source_key, filters, cone_deg, distance_mm, scint_mat, scint_thick, _source):
    """Stray signal for a setup other than the current one."""
    energies, photons = _source['energies'], _source['photons']
    total, fluorescence, scatter = propagate_stack(
        energies, photons, filters + [{'material': 'Air', 'thickness': distance_mm}],
        ct_physics._attenuation_table(), EDPL_FOLDER, {'beam_angle_deg': cone_deg})
    return stray_signal(energies, total, fluorescence + scatter, scint_mat, scint_thick)


def update_result(source, filters, cone_deg, distance_mm):
    """Recalculate only when an input that affects the beam has changed."""
    params = {'source': source['key'], 'filters': [f.copy() for f in filters],
              'cone': cone_deg, 'distance': distance_mm}
    if state.current is not None and state.current['params'] == params:
        return state.current
    energies, photons = source['energies'], source['photons']
    layers = filters + [{'material': 'Air', 'thickness': distance_mm}]
    total, fluorescence, scatter = propagate_stack(
        energies, photons, layers, ct_physics._attenuation_table(), EDPL_FOLDER,
        {'beam_angle_deg': cone_deg})
    state.previous = state.current
    state.current = {
        'params': params, 'label': describe_stack(filters), 'normalization': source['normalization'],
        'energies': energies, 'input': photons, 'total': total,
        'fluorescence': fluorescence, 'scatter': scatter,
        'metrics': summarize(energies, total, fluorescence, scatter, photons),
    }
    return state.current


def contrast_for(result, through_board):
    """Contrast of the two sample materials, optionally seen through the dense parts.

    ``equal_brightness`` is the same ratio the contrast filter finder ranks by:
    contrast to noise when the open beam deposits 1 GeV per measurement.
    """
    energies, photons = result['energies'], result['total']
    kernel = ct_physics.detector_response(energies, state.scint_mat, state.scint_thick)[1]
    open_signal = float(np.sum(photons * kernel * energy_bin_widths(energies)))
    stretch = 1.0
    if through_board:
        stretch = state.opt_path_mult
        photons = photons * np.exp(-stretch * (
            ct_physics.attenuation_exponent(state.opt_board_mat, energies, state.opt_board_thick)
            + ct_physics.attenuation_exponent(state.opt_dense_mat, energies, state.opt_dense_thick)))
    contrast = ct_physics.calculate_contrast(
        pd.DataFrame({'Energy_KeV': energies, 'Photons_per_s': photons}),
        state.mat_a, state.thick_a * stretch, state.mat_b, state.thick_b * stretch,
        state.scint_mat, state.scint_thick)
    contrast['equal_brightness'] = (
        contrast['cnr_per_sqrt_exposure'] * np.sqrt(1e6 / open_signal) if open_signal > 0 else 0.0)
    return contrast


# --- Sidebar: every input that describes the setup --------------------------

def diagram(distance_mm):
    svg = f'''<svg viewBox="0 0 600 190" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Source, filters, board and detector in a row" font-family="sans-serif" font-size="15" fill="#495057"
     style="background-color:#f8f9fa;border-radius:10px;border:1px solid #dee2e6;">
    <polygon points="50,90 545,38 545,142" fill="rgba(0,123,255,0.1)" stroke="rgba(0,123,255,0.5)"/>
    <circle cx="50" cy="90" r="10" fill="#343a40"/>
    <text x="50" y="122" text-anchor="middle">Source</text>
    <rect x="100" y="73" width="9" height="34" fill="#adb5bd"/><rect x="114" y="73" width="9" height="34" fill="#adb5bd"/>
    <text x="111" y="60" text-anchor="middle">Filters</text>
    <rect x="316" y="48" width="8" height="84" fill="#1e7145"/>
    <text x="320" y="38" text-anchor="middle">Board</text>
    <rect x="545" y="32" width="16" height="116" fill="#212529" rx="2"/><rect x="548" y="36" width="4" height="108" fill="#5c6bc0"/>
    <text x="553" y="168" text-anchor="middle">Detector</text>
    <path d="M50,166 V178 M50,172 H320 M320,166 V178" stroke="#6c757d" stroke-width="2"/>
    <text x="185" y="164" text-anchor="middle" font-weight="bold" fill="#212529">{distance_mm:g} mm</text>
    </svg>'''
    return ' '.join(part.strip() for part in svg.splitlines())


def source_section():
    """Draw the source inputs and return the chosen spectrum, or None."""
    st.subheader('1. X-ray source')
    local_files = sorted(
        f for f in os.listdir('.') if f.endswith('.csv') and 'attenuation' not in f.lower()
        and not f.startswith('emission_opt_results_') and f not in DEFAULT_SPECTRA)
    choice = st.selectbox('Spectrum', [GENERATE, UPLOAD, *DEFAULT_SPECTRA, *local_files], key='input_option')
    try:
        if choice == GENERATE:
            c1, c2, c3 = st.columns(3)
            anode = c3.selectbox('Anode', list(ANODE_KVP_RANGE), key='anode',
                                 help='Mo and Rh anodes are modeled only up to 50 kVp.')
            low, high = ANODE_KVP_RANGE[anode]
            state.kvp = min(max(state.kvp, low), high)
            c1.number_input('Voltage (kVp)', low, high, step=5.0, format='%g', key='kvp')
            c2.number_input('Current (µA)', 1.0, step=10.0, format='%g', key='current_ua',
                            help='1000 µA is 1 mA.')
        elif choice == UPLOAD:
            uploaded = st.file_uploader('Spectrum CSV', type=['csv'],
                                        help='Needs Energy_KeV and either Photons_per_s or Relative_Intensity columns.')
        st.number_input('Source to board (mm)', 1.0, step=10.0, format='%g', key='distance_mm',
                        help='Sets inverse-square brightness for generated spectra and the length of the air path '
                             'for all spectra. Imported spectra keep their own brightness.')
        if choice == GENERATE:
            with st.expander('More tube settings'):
                c1, c2 = st.columns(2)
                c1.number_input('Anode angle (deg)', 5.0, 30.0, step=1.0, format='%g', key='anode_angle')
                c2.selectbox('Tube window', TUBE_WINDOWS, key='tube_window')
                st.selectbox('Energy step (keV)', BIN_WIDTHS, key='bin_kev',
                             help='Finer steps resolve characteristic lines better and take longer.')
            args = (state.kvp, state.anode_angle, state.anode, state.bin_kev,
                    state.current_ua / 1000.0, state.distance_mm, state.tube_window)
            energies, photons = cached_spectrum(*args)
            return {'key': (choice, args), 'energies': energies, 'photons': photons,
                    'normalization': spectrum_normalization(None, generated=True)}
        if choice == UPLOAD:
            if uploaded is None:
                st.info('Choose a CSV file to see results.')
                return None
            content = uploaded.getvalue().decode('utf-8-sig')
        elif choice in DEFAULT_SPECTRA:
            content = DEFAULT_SPECTRA[choice]
        else:
            with open(choice, encoding='utf-8-sig') as f:
                content = f.read()
        energies, photons, normalization = read_spectrum_csv(content)
        # Identify files by content, so an edited file of the same name counts as new.
        return {'key': (choice, hashlib.sha256(content.encode()).hexdigest()), 'energies': energies,
                'photons': photons, 'normalization': normalization}
    except Exception as e:
        st.error(f'Could not load this spectrum: {e}')
        return None


def filter_section():
    """Draw the filter stack editor and return True if every layer is usable."""
    st.subheader('2. Filters')
    st.caption('Layer 1 is closest to the source. Type any element symbol or atomic number to use a '
               'material that is not in the list.')
    in_stack = {f['material'] for f in state.filters if f['material'] in SYM_TO_Z}
    options = ['Air'] + sorted(in_stack | set(state.enabled_materials), key=SYM_TO_Z.get)
    valid = True
    for i, layer in enumerate(state.filters):
        cols = st.columns([2.6, 3.2, 1, 1, 1], vertical_alignment='bottom')
        known = layer['material'] in DENSITIES
        state.setdefault(f'mat_sel_{i}', layer['material'])
        state.setdefault(f'thick_layer_{i}', layer['thickness'])
        cols[0].selectbox(f'Layer {i + 1}', options if known else options + [layer['material']],
                          key=f'mat_sel_{i}', accept_new_options=True, on_change=edit_layer, args=(i,))
        cols[1].number_input(f'Thickness {i + 1} (mm)', 0.0, step=0.05, format='%.3f',
                             key=f'thick_layer_{i}', on_change=edit_layer, args=(i,))
        cols[2].button('', icon=':material/arrow_upward:', type='tertiary', key=f'up_{i}', help='Move toward the source', on_click=move_layer, args=(i, -1),
                       disabled=i == 0, width='stretch')
        cols[3].button('', icon=':material/arrow_downward:', type='tertiary', key=f'down_{i}', help='Move toward the board', on_click=move_layer, args=(i, 1),
                       disabled=i == len(state.filters) - 1, width='stretch')
        cols[4].button('', icon=':material/close:', type='tertiary', key=f'remove_{i}', help='Remove this layer', on_click=remove_layer, args=(i,),
                       width='stretch')
        if not known:
            st.error(f"'{layer['material']}' is not an element symbol or atomic number.")
            valid = False
    if not state.filters:
        st.info('No filter yet. The result shows the unfiltered beam.')
    cols = st.columns(3)
    cols[0].button('Add layer', icon=':material/add:', on_click=add_layer, width='stretch')
    cols[1].button('Undo', icon=':material/undo:', on_click=undo_filters, width='stretch',
                   disabled=state.undo_filters is None or state.undo_filters == state.filters,
                   help='Go back to the stack before the last added, removed, moved or applied filter.')
    with cols[2].popover('Materials', width='stretch'):
        st.caption('Materials offered in the filter list and tried by the filter finder. '
                   'More materials make the finder slower.')
        c1, c2 = st.columns(2)
        c1.button('Select all', on_click=choose_materials, args=(PRACTICAL_FILTER_MATERIALS,), width='stretch')
        c2.button('Common set', on_click=choose_materials, args=(DEFAULT_ENABLED_MATERIALS,), width='stretch')
        cols = st.columns(4)
        for i, sym in enumerate(sorted(PRACTICAL_FILTER_MATERIALS, key=SYM_TO_Z.get)):
            state.setdefault(f'mat_enable_{sym}', sym in state.enabled_materials)
            cols[i % 4].checkbox(f'{sym} ({SYM_TO_Z[sym]})', key=f'mat_enable_{sym}',
                                 on_change=update_enabled_materials)
        if not any(state[f'mat_enable_{m}'] for m in PRACTICAL_FILTER_MATERIALS):
            st.warning('Nothing is selected, so the common set is used.')
    return valid


def set_typical_screen():
    state.scint_thick = {'Gadox': 0.14, 'CsI': 0.55}[state.scint_mat]


def sample_section():
    st.subheader('3. Sample and detector')
    c1, c2 = st.columns(2)
    c1.selectbox('Background material', CT_MATERIALS, key='mat_a')
    c2.number_input('Background (mm)', 0.0, step=0.1, format='%.3f', key='thick_a')
    c1.selectbox('Feature material', CT_MATERIALS, key='mat_b',
                 help='What you want to tell apart from the background, such as a copper trace on FR4.')
    c2.number_input('Feature (mm)', 0.0, step=0.01, format='%.3f', key='thick_b')
    c1.selectbox('Scintillator', SCINTILLATORS, key='scint_mat', on_change=set_typical_screen)
    c2.number_input('Scintillator (mm)', 0.0, step=0.01, format='%.3f', key='scint_thick')


def geometry_section():
    """Return the full acceptance angle for fluorescence and scatter, in degrees."""
    st.subheader('4. Beam and distances')
    c1, c2 = st.columns(2)
    c1.number_input('Source to detector (mm)', 2.0, step=10.0, format='%g', key='source_to_det_mm')
    farthest = state.source_to_det_mm - 1.0
    state.source_to_filter_mm = min(state.source_to_filter_mm, farthest)
    c2.number_input('Source to filter (mm)', 0.1, farthest, step=1.0, format='%g', key='source_to_filter_mm',
                    help='Measured from the focal spot. If you measure from the tube window, add the distance '
                         'from the focal spot to the window.')
    c1.number_input('Beam width (mm)', 1.0, step=10.0, format='%g', key='beam_width_mm',
                    help='At the detector, as set by the collimator. A beam wider than the detector lights more of the filter and '
                         'adds stray radiation without adding useful signal.')
    c2.number_input('Detector width (mm)', 1.0, step=10.0, format='%g', key='det_width_mm')
    with st.expander('Stray radiation angle'):
        st.caption('Filters also emit fluorescence and scatter in all directions. Only the part inside this '
                   'cone is counted as reaching the detector.')
        if st.checkbox('Set the angle by hand', key='manual_cone',
                       help='Ignores the beam width and the filter and detector distances above.'):
            return st.slider('Full cone angle (deg)', 1.0, 180.0, step=1.0, key='cone_deg')
        # Each pixel sees stray radiation from the whole lit part of the filter, so
        # the beam sets the angle, not the detector.
        cone = acceptance_cone_from_geometry(state.source_to_det_mm - state.source_to_filter_mm, state.beam_width_mm)
        st.write(f'Full cone angle, from the beam width and distances: **{cone:.1f}°**')
        return cone


# --- Results ---------------------------------------------------------------

def set_pin(result):
    state.pinned = result


def comparison_bar(result):
    """Draw the pin controls and return the result that changes are measured from."""
    text, action = st.columns([4, 1.2], vertical_alignment='center')
    reference = state.pinned or state.previous
    if reference is not None and reference['normalization'] != result['normalization']:
        reference = None
    text.markdown(f"**Filters:** {result['label']}")
    if state.pinned is None:
        action.button('Pin to compare', icon=':material/keep:', on_click=set_pin, args=(result,), width='stretch',
                      help='Keep this result as a baseline. Later changes are compared with it, and its '
                           'curve stays on the chart.')
        if reference is not None:
            text.caption('Changes are from the previous settings. Pin a result to compare against it instead.')
    else:
        action.button('Unpin', icon=':material/keep_off:', on_click=set_pin, args=(None,), width='stretch')
        if reference is None:
            text.caption(f"Pinned: {state.pinned['label']}. It uses different units, so it can't be compared.")
        else:
            text.caption(f"Changes are from the pinned result: {state.pinned['label']}")
    return reference


def setup_warnings(source, result, cone_deg):
    """Point out setup changes that lower stray radiation without dimming the beam."""
    now = result_stray_signal(result)
    if now <= 0:
        return

    def signal_with(filters, cone):
        return alternative_stray_signal(source['key'], filters, cone, state.distance_mm,
                                        state.scint_mat, state.scint_thick, source)

    ordered = heaviest_first(state.filters)
    if ordered != state.filters:
        better = signal_with(ordered, cone_deg)
        if better < now * (1 - WORTHWHILE_CUT):
            text, action = st.columns([4, 1.2], vertical_alignment='center')
            text.warning(f'**Filter order:** {describe_stack(ordered)} would cut stray signal from {now:.2%} to '
                         f'{better:.2%} of the direct signal. Heavier metals belong nearer the source, so the lighter '
                         'ones absorb their fluorescence.')
            action.button('Reorder filters', icon=':material/swap_vert:', on_click=set_filters, args=(ordered,),
                          width='stretch')
    if state.manual_cone:
        return
    if state.beam_width_mm > state.det_width_mm:
        cone = acceptance_cone_from_geometry(state.source_to_det_mm - state.source_to_filter_mm, state.det_width_mm)
        better = signal_with(state.filters, cone)
        st.warning(f'**Beam width:** the beam is wider than the detector. Limiting it to {state.det_width_mm:g} mm '
                   f'would cut stray signal from {now:.2%} to {better:.2%} of the direct signal.')
    if state.source_to_filter_mm >= state.distance_mm:
        st.warning('**Filter position:** the filter is behind the board. In simulations this added far more stray '
                   'radiation than it removed, so keep the filter at the tube.')


def shadow_note():
    """Say how wide a dense part must be to keep filter stray out of its shadow."""
    if state.manual_cone:
        return
    if state.distance_mm >= state.source_to_det_mm:
        st.info(f"'Source to board' ({state.distance_mm:g} mm) must be shorter than 'Source to detector' "
                f'({state.source_to_det_mm:g} mm) to work out which parts block stray radiation.')
        return
    width = stray_blocking_width_mm(state.source_to_filter_mm, state.distance_mm, state.source_to_det_mm,
                                    state.beam_width_mm)
    st.caption(f'**Behind dense parts:** parts wider than about {width:.2g} mm also block the stray radiation from '
               'the filters. Behind smaller ones some of it gets through and lowers contrast. A filter closer to '
               'the source makes this size smaller. Scatter from the board is not included.')


def units(result):
    relative = result['normalization'] == 'relative/keV'
    area = '/cm²' if result['normalization'] == 'photons/cm2/s/keV' else ''
    return relative, area


def spectrum_tab(result, reference):
    metrics = result['metrics']
    before = reference['metrics'] if reference else None
    relative, area = units(result)
    per_area = ' (per cm²)' if area else ''

    def change(name):
        return percent_change(metrics[name], before[name]) if before else None

    def show_energy(value):
        return f'{format_count(value)} a.u.' if relative else format_si(value * KEV_TO_JOULE, 'W')

    cols = st.columns(4)
    cols[0].metric('Average energy', f"{metrics['mean_kev']:.1f} keV",
                   delta=f"{metrics['mean_kev'] - before['mean_kev']:+.1f} keV" if before else None,
                   help='Higher means a harder, more penetrating beam.')
    cols[1].metric('Beam energy kept', f"{metrics['kept']:.1%}", delta=change('kept'),
                   help='Energy reaching the board as a share of the unfiltered beam, after filters and air.')
    cols[2].metric('Beam power at board' + per_area, show_energy(metrics['energy']), delta=change('energy'))
    cols[3].metric('Photons at board' + (' (a.u.)' if relative else ' (/s/cm²)' if area else ' (/s)'),
                   format_count(metrics['photons']), delta=change('photons'))
    stray = metrics['fluorescence'] + metrics['scatter']
    cols = st.columns(4)
    cols[0].metric('Stray share of beam', f"{metrics['fluorescence_share'] + metrics['scatter_share']:.3%}",
                   delta=percent_change(metrics['fluorescence_share'] + metrics['scatter_share'],
                                        before['fluorescence_share'] + before['scatter_share']) if before else None,
                   delta_color='inverse',
                   help='Fluorescence and scatter from the filters, inside the stray radiation angle, as a share '
                        f'of all beam energy at the board: {show_energy(stray)}{per_area}.')
    cols[1].metric('Fluorescence', f"{metrics['fluorescence_share']:.3%}", delta=change('fluorescence_share'),
                   delta_color='inverse', help=f"{show_energy(metrics['fluorescence'])}{per_area} at the board.")
    cols[2].metric('Scatter', f"{metrics['scatter_share']:.3%}", delta=change('scatter_share'),
                   delta_color='inverse', help=f"{show_energy(metrics['scatter'])}{per_area} at the board (Compton and Rayleigh).")
    signal = result_stray_signal(result)
    cols[3].metric('Stray signal at detector', f'{signal:.2%}',
                   delta=percent_change(signal, result_stray_signal(reference)) if before else None,
                   delta_color='inverse',
                   help='Detector signal from filter fluorescence and scatter, compared with the direct signal where '
                        'nothing blocks the beam. The scintillator stops soft fluorescence well, so this can be '
                        'larger than the share of beam energy.')
    if stray > 0:
        shadow_note()

    c1, c2, c3 = st.columns(3, vertical_alignment='bottom')
    show_stray = c1.checkbox('Show fluorescence and scatter', value=True, key='show_stray')
    log_y = c2.checkbox('Logarithmic scale', key='log_y', help='Makes the small fluorescence and scatter curves visible.')
    display_bin = c3.selectbox('Chart detail', [1.0, 0.5, 'Native'], key='display_bin',
                               format_func=lambda v: 'Full resolution' if v == 'Native' else f'{v:g} keV steps',
                               help='Changes the drawing only. Wider steps keep the sharp tungsten lines from '
                                    'dwarfing the rest of the curve.')
    energies = result['energies']
    in_x, in_y = rebin(energies, result['input'], display_bin)
    out_x, out_y = rebin(energies, result['total'], display_bin)
    fig = go.Figure([line(in_x, in_y, 'Before filters', GRAY, 'dot')])
    if state.pinned is not None and reference is state.pinned:
        x, y = rebin(reference['energies'], reference['total'], display_bin)
        fig.add_trace(line(x, y, f"Pinned: {reference['label']}", VIOLET, 'dash'))
    fig.add_trace(line(out_x, out_y, 'At the board', BLUE))
    if show_stray:
        fig.add_trace(line(*rebin(energies, result['fluorescence'], display_bin), 'Fluorescence', ORANGE))
        fig.add_trace(line(*rebin(energies, result['scatter'], display_bin), 'Scatter', AQUA))
    top_in, top_out = float(np.max(in_y)), float(np.max(out_y))
    if log_y:
        top = np.log10(max(top_in, top_out, 1e-30))
        yaxis = dict(type='log', range=[top - 9, top + 0.3], exponentformat='power')
    else:
        # A strong filter would be a flat line next to the unfiltered beam.
        yaxis = dict(range=[0, max(min(top_in, top_out * 1.5), top_out) * 1.03 or 1.0])
        if top_in > top_out * 1.5 > 0:
            st.caption("The scale follows the filtered beam, so the 'Before filters' curve runs off the top.")
    style_chart(fig, 'Energy (keV)', 'Relative intensity per keV' if relative else f'Photons/s{area}/keV',
                xaxis=dict(range=[0, float(energies[-1]) * 1.02]), yaxis=yaxis, hovermode='x unified')
    fig.update_traces(hovertemplate='%{y:.3g}')
    st.plotly_chart(fig, width='stretch', key='spectrum_chart')

    cols = st.columns(3)
    for col, name, label in ((cols[0], 'total', 'Beam CSV'), (cols[1], 'fluorescence', 'Fluorescence CSV'),
                             (cols[2], 'scatter', 'Scatter CSV')):
        frame = pd.DataFrame({'Energy_KeV': energies, 'Photons_per_s': result[name],
                              'Normalization': result['normalization']})
        col.download_button(label, frame.to_csv(index=False), icon=':material/download:', width='stretch',
                            file_name='result.csv' if name == 'total' else f'result_{name}.csv', mime='text/csv')
    with st.expander('What this estimate leaves out'):
        st.write('Fluorescence and scatter come from a flat-filter model: K fluorescence plus single Compton and '
                 'Rayleigh scatter. Scatter from the board itself, L fluorescence and repeated interactions inside '
                 'one filter are not included. CSV files record the units, and imported spectra without a unit '
                 'column keep the units implied by their column name.')


def contrast_tab(result, reference):
    st.write(f'How well **{state.thick_b:g} mm {state.mat_b}** stands out from **{state.thick_a:g} mm {state.mat_a}** '
             'with the current filters. Change the materials under "Sample and detector".')
    through_board = st.checkbox(
        'Look through the board and dense part', key='contrast_through_board',
        help="Uses the board, dense part and path length set under 'Find a filter', so both tabs describe the same "
             'case. Turn it off to see the two materials with nothing else in the way.')
    if through_board:
        st.caption(f'In the way: {state.opt_board_thick:g} mm {state.opt_board_mat} and {state.opt_dense_thick:g} mm '
                   f'{state.opt_dense_mat}, with every path {state.opt_path_mult:g} times longer.')
    else:
        st.caption('Filters usually lower the contrast of thin parts with nothing in the way. They pay off when '
                   'the beam has to pass through dense parts.')
    try:
        now = contrast_for(result, through_board)
        before = contrast_for(reference, through_board) if reference else None
    except Exception as e:
        st.error(f'Contrast calculation failed: {e}')
        return
    relative, area = units(result)
    unit = 'a.u.' if relative else f'keV/s{area}'

    def change(name):
        return percent_change(now[name], before[name]) if before else None

    cols = st.columns(3)
    cols[0].metric('Contrast', f"{now['contrast']:.2%}", delta=change('contrast'),
                   help='Signal difference divided by the background signal.')
    cols[1].metric('Contrast to noise, same brightness', format_count(now['equal_brightness']),
                   delta=change('equal_brightness'),
                   help='Exposure is raised until the open beam is equally bright with every filter. This is what the '
                        'filter finder improves. Compare values between filters, not with a real image.')
    cols[2].metric('Contrast to noise, same exposure', format_count(now['cnr_per_sqrt_exposure']),
                   delta=change('cnr_per_sqrt_exposure'),
                   help='Exposure time and current stay the same, so filters that dim the beam score lower. Compare '
                        'values between filters, not with a real image.')
    st.caption(f"Detector signal: {format_count(now['signal_A'])} through {state.mat_a} and "
               f"{format_count(now['signal_B'])} through {state.mat_b} ({unit}).")
    ax, ay = rebin(now['df_A']['Energy_KeV'], now['df_A']['Energy_Deposited_keV_per_s'], state.display_bin)
    _, by = rebin(now['df_B']['Energy_KeV'], now['df_B']['Energy_Deposited_keV_per_s'], state.display_bin)
    fig = go.Figure([
        line(ax, ay, f'Background: {state.mat_a}', BLUE),
        line(ax, by, f'Feature: {state.mat_b}', ORANGE),
        line(ax, np.abs(ay - by), 'Difference', AQUA, 'dash')])
    fig.update_traces(hovertemplate='%{y:.3g}')
    st.plotly_chart(style_chart(fig, 'Energy (keV)', f'Detector signal ({unit}/keV)', hovermode='x unified'),
                    width='stretch', key='contrast_chart')
    st.caption('The difference curve shows which energies create the contrast.')


# --- Filter finder ---------------------------------------------------------

def apply_buttons(prefix, options, on_apply):
    """Offer the best options as buttons, and the remaining ones in a list."""
    if not options:
        return
    st.markdown('**Use one of these filters**')
    cols = st.columns(4)
    for i, option in enumerate(options[:4]):
        cols[i].button(f"Use {describe_stack([option])}", key=f'{prefix}_apply_{i}', on_click=on_apply,
                       args=(option,), type='primary' if i == 0 else 'secondary', width='stretch')
    if len(options) > 4:
        c1, c2 = st.columns([3, 1], vertical_alignment='bottom')
        other = c1.selectbox('Other options', range(4, len(options)), key=f'{prefix}_other',
                             format_func=lambda i: describe_stack([options[i]]))
        c2.button('Use this one', key=f'{prefix}_apply_other', on_click=on_apply, args=(options[other],),
                  width='stretch')


def filter_options(frame):
    """Applicable layers from a ranked table; zero thickness means no filter."""
    layers = [{'material': row.Filter_Material, 'thickness': round(float(row.Thickness_mm), 3)}
              for row in frame.itertuples()]
    return [layer for layer in layers if layer['thickness'] > 0]


def warn_if_outdated(found, inputs):
    if found['inputs'] != inputs:
        st.warning('Your settings have changed since this search. Run it again to update the list.')


def curve_colors(frame):
    """Give each charted material a color by its rank in the search."""
    return dict(zip(frame['Filter_Material'].head(MAX_CURVES), SERIES_COLORS))


def apply_contrast_filter(layer):
    base = state.contrast_opt['base']
    state.contrast_opt['applied'] = layer
    set_filters(base + [layer])


def contrast_finder(source, cone_deg):
    st.write(f'Finds the filter that best separates **{state.thick_b:g} mm {state.mat_b}** from '
             f'**{state.thick_a:g} mm {state.mat_a}** when dense parts are in the way.')
    c1, c2, c3 = st.columns(3)
    c1.selectbox('Board material', CT_MATERIALS, key='opt_board_mat')
    c1.number_input('Board thickness (mm)', 0.0, step=0.1, format='%.2f', key='opt_board_thick')
    c2.selectbox('Dense part in the way', CT_MATERIALS, key='opt_dense_mat')
    c2.number_input('Dense part thickness (mm)', 0.0, step=0.1, format='%.2f', key='opt_dense_thick')
    c3.number_input('Path length multiplier', 1.0, step=0.5, format='%g', key='opt_path_mult',
                    help='Rays that cross the board at a steep angle travel through more material. '
                         '3 is about 70 degrees from straight on.')
    c3.number_input('Longest exposure allowed (x)', 1.0, 100.0, step=0.5, format='%g', key='opt_time_limit',
                    help='Filters dim the beam. 5 means the exposure may be up to 5 times longer than without '
                         'the new filter.')
    st.checkbox('Keep my current filters and add one more layer', key='opt_add_layer',
                help='Otherwise the filter you pick replaces the current stack.')
    with st.expander('More options'):
        st.text_input('Also try these elements', key='opt_custom', placeholder='for example: 29 Au C',
                      help='Symbols or atomic numbers separated by spaces.')
        st.checkbox('Count filter fluorescence and scatter as noise', key='opt_fog',
                    help='More realistic, but slower.')

    found = state.contrast_opt
    base = [f.copy() for f in state.filters] if state.opt_add_layer else []
    if found and state.opt_add_layer and found.get('applied') and base == found['base'] + [found['applied']]:
        base = found['base']  # The stack changed only because a found filter was applied.
    custom = [normalize_material(name) for name in state.opt_custom.replace(',', ' ').split()]
    unknown = [name for name in custom if name not in SYM_TO_Z]
    if unknown:
        st.error(f"Not an element symbol or atomic number: {', '.join(unknown)}")
    inputs = {'source': source['key'], 'base': base, 'custom': custom, 'materials': state.enabled_materials,
              'cone': cone_deg if state.opt_fog else None, 'distance': state.distance_mm,
              **{key: state[key] for key in (
                  'mat_a', 'thick_a', 'mat_b', 'thick_b', 'scint_mat', 'scint_thick', 'opt_board_mat',
                  'opt_board_thick', 'opt_dense_mat', 'opt_dense_thick', 'opt_path_mult', 'opt_time_limit',
                  'opt_fog')}}
    if st.button('Find filters', key='run_contrast', type='primary', disabled=bool(unknown)):
        try:
            with st.spinner('Trying materials and thicknesses...'):
                energies = source['energies']
                exponent = ct_physics.attenuation_exponent('Air', energies, state.distance_mm)
                for layer in base:
                    exponent = exponent + ct_physics.attenuation_exponent(
                        layer['material'], energies, layer['thickness'])
                sweep, best = ct_optimizer.run_filter_optimization(
                    energies=energies, raw_photons=source['photons'] * np.exp(-exponent),
                    target_a_mat=state.mat_a, target_a_thick=state.thick_a,
                    target_b_mat=state.mat_b, target_b_thick=state.thick_b,
                    shadow1_mat=state.opt_board_mat, shadow1_thick=state.opt_board_thick,
                    shadow2_mat=state.opt_dense_mat, shadow2_thick=state.opt_dense_thick,
                    scint_mat=state.scint_mat, scint_thick=state.scint_thick,
                    path_multiplier=state.opt_path_mult, time_penalty_limit=state.opt_time_limit,
                    extra_filters=custom, filter_materials=list(state.enabled_materials),
                    include_secondary_fog=state.opt_fog, geom_params={'beam_angle_deg': cone_deg})
            state.contrast_opt = {'inputs': inputs, 'base': base, 'sweep': sweep, 'best': best,
                                  'limit': state.opt_time_limit, 'fog': state.opt_fog}
        except Exception as e:
            st.error(f'The search failed: {e}')

    found = state.contrast_opt
    if not found:
        return
    warn_if_outdated(found, inputs)
    sweep, best = found['sweep'], found['best']
    baseline_name = 'your current filters' if found['base'] else 'no filter'
    baseline = float(sweep.loc[sweep['Thickness_mm'] == 0, 'Dynamic_CNR'].iloc[0])
    if baseline <= 0:
        st.info('The background and feature give the same signal, so no filter can separate them.')
        return
    helpful = best[best['Thickness_mm'] >= 0.0005]
    if helpful.empty:
        st.info(f'None of these materials improves on {baseline_name} within the exposure limit.')
        return
    table = pd.DataFrame({
        'Material': helpful['Filter_Material'], 'Thickness (mm)': helpful['Thickness_mm'],
        'gain': (helpful['Dynamic_CNR'] / baseline - 1) * 100, 'Exposure': helpful['Time_Penalty']})
    config = {
        'Thickness (mm)': st.column_config.NumberColumn(format='%.3f'),
        'gain': st.column_config.NumberColumn('Contrast to noise gain', format='%+.1f%%',
                                              help=f'Compared with {baseline_name}, at the same detector brightness.'),
        'Exposure': st.column_config.NumberColumn('Exposure needed', format='%.1fx',
                                                  help=f'Exposure time compared with {baseline_name}.')}
    if found['fog']:
        table['stray'] = helpful['Secondary_Fog_Pct']
        config['stray'] = st.column_config.NumberColumn('Stray share', format='%.2f%%')
    st.markdown(f'**Best thickness of each material, compared with {baseline_name}**')
    st.dataframe(table, column_config=config, hide_index=True, width='stretch')
    left_out = len(best) - len(helpful)
    if left_out:
        st.caption(f"Not listed because they don't help: "
                   f"{', '.join(best.loc[~best.index.isin(helpful.index), 'Filter_Material'])}.")
    apply_buttons('contrast', filter_options(helpful), apply_contrast_filter)

    fig = go.Figure()
    for material, color in curve_colors(helpful).items():
        curve = sweep[(sweep['Filter_Material'] == material) & (sweep['Time_Penalty'] <= found['limit'] * 1.0001)]
        fig.add_trace(line(curve['Time_Penalty'], (curve['Dynamic_CNR'] / baseline - 1), material, color,
                           customdata=curve['Thickness_mm'],
                           hovertemplate='%{customdata:.3f} mm: %{y:+.1%} at %{x:.1f}x exposure'))
    st.plotly_chart(style_chart(fig, 'Exposure needed (x)', 'Contrast to noise gain', 380,
                                yaxis=dict(tickformat='+.0%')), width='stretch', key='contrast_opt_chart')
    st.caption(f'Each line gets thicker to the right. The chart shows the top {MAX_CURVES} materials.')
    with st.expander('How this is calculated'):
        st.write('Exposure is set so the open-air part of the detector reaches the same brightness with every '
                 'filter, and noise is ideal photon noise in both rays. Scatter from the board, light spread in '
                 'the scintillator and electronic noise are left out, so use this to rank filters.')


def apply_fluorescence_filter(layer):
    found = state.fluor_opt
    index = len(found['upstream'])
    filters = [f.copy() for f in state.filters]
    # A second choice replaces the first one, so options are quick to compare.
    replace = found.get('applied') is not None and filters[index:index + 1] == [found['applied']]
    filters[index:index + int(replace)] = [layer]
    found['applied'] = layer
    set_filters(filters)


def fluorescence_finder(source, cone_deg):
    st.write('Filters glow with their own X-rays (fluorescence). This finds a layer to put behind them that absorbs '
             'the glow and keeps as much of the main beam as possible.')
    if not state.filters:
        st.info('Add a filter in the sidebar first.')
        return
    filters = [f.copy() for f in state.filters]
    count = len(filters)
    if state.get('fluor_depth') not in range(1, count + 1):
        state.fluor_depth = count
    if count > 1:
        st.selectbox('Put the new layer behind', range(1, count + 1), key='fluor_depth',
                     format_func=lambda n: describe_stack(filters[:n]))
    else:
        st.write(f'New layer goes behind **{describe_stack(state.filters)}**.')
    upstream = filters[:state.fluor_depth]
    st.checkbox('Reduce scatter too', key='fluor_scatter',
                help='Ranks by fluorescence plus scatter, which avoids thick light filters that scatter a lot. Slower.')
    inputs = {'source': source['key'], 'upstream': upstream, 'scatter': state.fluor_scatter, 'cone': cone_deg,
              'materials': state.enabled_materials, 'distance': state.distance_mm}
    if st.button('Find filters', key='run_fluor', type='primary'):
        try:
            with st.spinner('Trying materials and thicknesses...'):
                energies = source['energies']
                sweep, best = ct_optimizer.run_fluorescence_optimization(
                    energies=energies, raw_photons=source['photons'],
                    candidate_materials=list(state.enabled_materials), geom_params={'beam_angle_deg': cone_deg},
                    downstream_transmission=np.exp(
                        -ct_physics.attenuation_exponent('Air', energies, state.distance_mm)),
                    include_scatter=state.fluor_scatter, upstream_filters=upstream)
            state.fluor_opt = {'inputs': inputs, 'upstream': upstream, 'sweep': sweep, 'best': best,
                               'scatter': state.fluor_scatter}
        except Exception as e:
            st.error(f'The search failed: {e}')

    found = state.fluor_opt
    if not found:
        return
    warn_if_outdated(found, inputs)
    sweep, best = found['sweep'], found['best']
    if sweep.empty:
        st.info('These filters give off no fluorescence that reaches the board, so no extra layer is needed.')
        return
    removed = 'Secondary_elim' if found['scatter'] else 'F_elim'
    removed_label = 'Stray radiation removed' if found['scatter'] else 'Fluorescence removed'
    helpful = best[(best['Thickness_mm'] > 0) & (best['Score'] > 0)]
    if helpful.empty:
        st.info('None of these materials removes more than it adds.')
        return
    table = pd.DataFrame({'Material': helpful['Filter_Material'], 'Thickness (mm)': helpful['Thickness_mm'],
                          removed_label: helpful[removed] * 100, 'Main beam kept': helpful['P_kept'] * 100})
    st.markdown(f"**Best layers behind {describe_stack(found['upstream'])}**")
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        'Thickness (mm)': st.column_config.NumberColumn(format='%.3f'),
        removed_label: st.column_config.NumberColumn(format='%.1f%%'),
        'Main beam kept': st.column_config.NumberColumn(format='%.1f%%')})
    if helpful[removed].iloc[0] < 0.05:
        st.info('No material helps much here. Each one removes little, or costs most of the main beam.')
    st.caption('Ranked by the share removed times the square of the beam kept, so losing beam counts heavily.')
    apply_buttons('fluor', filter_options(helpful), apply_fluorescence_filter)

    fig = go.Figure()
    for material, color in curve_colors(helpful).items():
        curve = sweep[sweep['Filter_Material'] == material]
        fig.add_trace(line(1 - curve['P_kept'], curve[removed], material, color, customdata=curve['Thickness_mm'],
                           hovertemplate='%{customdata:.2f} mm: %{y:.1%} removed, %{x:.1%} of beam lost'))
    lowest = float(helpful[removed].min())
    st.plotly_chart(style_chart(fig, 'Main beam lost', removed_label, 380, xaxis=dict(tickformat='.0%', range=[0, 1]),
                                yaxis=dict(tickformat='.0%', range=[min(0.0, lowest) - 0.02, 1.02])),
                    width='stretch', key='fluor_opt_chart')
    st.caption(f'Higher and further left is better. The chart shows the top {MAX_CURVES} materials.')


def apply_hardening_filter(layer):
    set_filters([layer])


def hardening_finder(source):
    st.write('Finds filters that cut the soft, low-energy part of the beam and keep everything above a cutoff.')
    highest = float(np.floor(source['energies'][-1])) - 1.0
    if highest < 5.0:
        st.info('This spectrum has too little energy range for a cutoff search.')
        return
    state.harden_threshold = min(state.harden_threshold, highest)
    c1, c2 = st.columns(2)
    c1.number_input('Cutoff energy (keV)', 5.0, highest, step=1.0, format='%g', key='harden_threshold',
                    help='57 keV sits just below the tungsten K-alpha lines.')
    c2.number_input('Thickest filter to try (mm)', 0.1, 10.0, step=0.1, format='%g', key='harden_max_thick')
    st.checkbox('Only try the materials ticked in the sidebar', key='harden_enabled_only',
                help=f'Otherwise all {len(PRACTICAL_FILTER_MATERIALS)} practical foil materials are tried.')
    materials = list(state.enabled_materials) if state.harden_enabled_only else None
    inputs = {'source': source['key'], 'distance': state.distance_mm, 'cutoff': state.harden_threshold,
              'thickest': state.harden_max_thick, 'materials': materials}
    if st.button('Find filters', key='run_harden', type='primary'):
        try:
            with st.spinner('Trying materials and thicknesses...'):
                energies = source['energies']
                air = np.exp(-ct_physics.attenuation_exponent('Air', energies, state.distance_mm))
                best = run_emission_optimizer(
                    max_thickness_mm=state.harden_max_thick, threshold_kev=state.harden_threshold,
                    filter_materials=materials, spectrum=(energies, source['photons'] * air))
            state.harden_opt = {'inputs': inputs, 'best': best, 'cutoff': state.harden_threshold}
        except Exception as e:
            st.error(f'The search failed: {e}')

    found = state.harden_opt
    if not found:
        return
    warn_if_outdated(found, inputs)
    best, cutoff = found['best'], found['cutoff']
    st.markdown('**Best thickness of each material, compared with no filter**')
    st.dataframe(best[['Filter_Material', 'Thickness_mm', 'Removed_Low_Pct', 'Kept_High_Pct']],
                 hide_index=True, width='stretch', column_config={
        'Filter_Material': 'Material',
        'Thickness_mm': st.column_config.NumberColumn('Thickness (mm)', format='%.3f'),
        'Removed_Low_Pct': st.column_config.NumberColumn(f'Removed below {cutoff:g} keV', format='%.1f%%'),
        'Kept_High_Pct': st.column_config.NumberColumn(f'Kept above {cutoff:g} keV', format='%.1f%%')})
    st.caption('Ranked by the share removed below the cutoff times the square of the share kept above it. Filter '
               'fluorescence and scatter are left out here, so check the Spectrum tab after choosing one.')
    st.write('Choosing a filter replaces your current stack.')
    apply_buttons('harden', filter_options(best), apply_hardening_filter)


# --- Exposure planner ------------------------------------------------------

def planner_tab():
    st.write('Enter an exposure you have already recorded, and this estimates the frame time your current filters need.')
    if state.input_option != GENERATE:
        st.info(f"Set the spectrum to '{GENERATE}' in the sidebar to use the planner.")
        return
    recorded, planned = st.columns(2)
    with recorded.container(border=True):
        st.markdown('**Recorded shot**')
        st.text_input('Filters used (mm)', key='exp_ref_filters', help="For example 'Cu 0.5, Al 1'. Leave empty for none.")
        st.number_input('Source to detector (mm)', 1.0, step=10.0, format='%g', key='exp_ref_distance')
        st.number_input('Tube current (µA)', 0.1, step=5.0, format='%g', key='exp_ref_current')
        st.number_input('Frame time (ms)', 0.1, step=10.0, format='%g', key='exp_ref_frame')
        st.number_input('Brightness reached (0 to 1)', 0.001, 1.0, step=0.05, format='%.3f', key='exp_ref_level',
                        help='Share of the detector full scale, after subtracting the dark level.')
    with planned.container(border=True):
        st.markdown('**Next shot**')
        st.text_input('Filters from the sidebar', value=describe_stack(state.filters), disabled=True)
        st.number_input('Source to detector (mm) ', 1.0, step=10.0, format='%g', key='exp_new_distance')
        st.number_input('Tube current (µA) ', 0.1, step=5.0, format='%g', key='exp_new_current')
        st.number_input('Brightness wanted (0 to 1)', 0.001, 1.0, step=0.05, format='%.3f', key='exp_target_level')
    try:
        plan = cached_plan(
            {'filters': parse_filter_stack(state.exp_ref_filters), 'distance_mm': state.exp_ref_distance,
             'current_ua': state.exp_ref_current, 'frame_ms': state.exp_ref_frame, 'level': state.exp_ref_level},
            {'filters': state.filters, 'distance_mm': state.exp_new_distance, 'current_ua': state.exp_new_current},
            state.exp_target_level, kvp=state.kvp, th=state.anode_angle, targ=state.anode, dk=0.5,
            tube_window=state.tube_window, scint_mat=state.scint_mat, scint_thick=state.scint_thick)
    except Exception as e:
        st.error(f'Exposure estimate failed: {e}')
        return
    cols = st.columns(3)
    cols[0].metric('Frame time needed', f"{plan['frame_ms']:.0f} ms" if plan['frame_ms'] >= 10 else f"{plan['frame_ms']:.2g} ms")
    cols[1].metric('Brightness at the recorded frame time', f"{plan['level_at_reference_time']:.3f}")
    cols[2].metric('Signal compared with the recorded shot', f"{plan['signal_ratio']:.3g}x",
                   help='At the same current and frame time.')
    if plan['level_at_reference_time'] >= 1.0:
        st.warning('The next shot would saturate the detector at the recorded frame time.')
    st.caption(f'Both shots must use {state.kvp:g} kVp, the same tube and scintillator settings from the sidebar, and '
               'the same detector gain and binning. Only the main beam is counted, so confirm with a test shot.')


# --- Page ------------------------------------------------------------------

init_state()
with st.sidebar:
    source = source_section()
    stack_valid = filter_section()
    sample_section()
    cone_angle = geometry_section()
    st.markdown(diagram(state.distance_mm), unsafe_allow_html=True)
    st.button('Reset settings', on_click=reset_settings, icon=':material/restart_alt:',
              help='Puts every setting back to its starting value. Filters and materials are kept.')

st.title('X-ray Spectrum Calculator')
st.caption('Results update as you change the settings. They are model estimates that have not been checked against '
           'scanner measurements.')

result = None
if source is not None and stack_valid:
    try:
        result = update_result(source, state.filters, cone_angle, state.distance_mm)
    except Exception as e:
        st.error(f'Calculation failed: {e}')
elif not stack_valid:
    st.warning('Fix the filter marked in the sidebar to see results.')
else:
    st.info('Choose a spectrum in the sidebar to see results.')

if result is not None:
    reference = comparison_bar(result)
    setup_warnings(source, result, cone_angle)
    spectrum, contrast, finder, planner = st.tabs(
        ['Spectrum', 'Contrast', 'Find a filter', 'Plan an exposure'])
    with spectrum:
        spectrum_tab(result, reference)
    with contrast:
        contrast_tab(result, reference)
    with finder:
        best_contrast, clean_up, harden = st.tabs(
            ['Best contrast', 'Absorb filter fluorescence', 'Cut soft X-rays'])
        with best_contrast:
            contrast_finder(source, cone_angle)
        with clean_up:
            fluorescence_finder(source, cone_angle)
        with harden:
            hardening_finder(source)
    with planner:
        planner_tab()

remember_settings()
