"""Headless smoke tests of the Streamlit app."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app_settings import DEFAULTS, clean_setting, load_settings

ROOT = Path(__file__).resolve().parent


class AppTests(unittest.TestCase):
    """Run in a scratch directory so saved user settings are not touched."""

    @classmethod
    def setUpClass(cls):
        cls.previous = os.getcwd()
        cls.scratch = tempfile.mkdtemp()
        # Copies rather than links: Windows restricts symbolic links.
        shutil.copy(ROOT / 'attenuation_coefficients_long.csv', cls.scratch)
        shutil.copytree(ROOT / 'pyne_edpl', Path(cls.scratch) / 'pyne_edpl')
        os.chdir(cls.scratch)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.previous)
        shutil.rmtree(cls.scratch)

    def start(self, filters):
        Path('.last_filters.json').write_text(json.dumps(filters))
        Path('.app_settings.json').unlink(missing_ok=True)
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
        self.check(app)
        return app

    def check(self, app):
        self.assertEqual([e.message for e in app.exception], [])
        self.assertEqual([e.value for e in app.error], [])

    @staticmethod
    def widget(collection, label):
        return next(w for w in collection if w.label == label)

    def test_molybdenum_anode_uses_a_supported_voltage(self):
        app = self.start([])
        app.selectbox(key='anode').select('Mo').run()
        self.assertEqual(app.number_input(key='kvp').value, 50.0)
        self.check(app)

    def test_every_finder_and_planner_accept_saved_filters(self):
        app = self.start([{'material': 'cu', 'thickness': 0.035}, {'thickness': 1.0}])
        self.assertEqual(app.session_state.filters, [{'material': 'Cu', 'thickness': 0.035}])
        app.checkbox(key='opt_add_layer').check()
        app.number_input(key='opt_time_limit').set_value(10.0)
        for key in ('run_contrast', 'run_fluor', 'run_harden'):
            app.button(key=key).click().run()
            self.check(app)
        self.assertIn('Frame time needed', [m.label for m in app.metric])
        found = app.session_state.contrast_opt
        gain = (found['best']['Dynamic_CNR'].iloc[0]
                / found['sweep'].query('Thickness_mm == 0')['Dynamic_CNR'].iloc[0] - 1)
        # Applying keeps the existing layer, swaps on a second choice, and can be undone.
        applied = []
        for index in (0, 1):
            app.button(key=f'contrast_apply_{index}').click().run()
            self.check(app)
            self.assertEqual(len(app.session_state.filters), 2)
            self.assertEqual(app.session_state.filters[0], {'material': 'Cu', 'thickness': 0.035})
            if index == 0:
                # The contrast tab must show about the gain that the finder promised.
                shown = next(m.delta for m in app.metric if m.label == 'Contrast to noise, same brightness')
                self.assertAlmostEqual(float(shown.rstrip('%')) / 100, gain, delta=0.05)
            applied.append(app.session_state.filters[1])
        self.assertNotEqual(applied[0], applied[1])
        self.widget(app.button, 'Undo').click().run()
        self.assertEqual(app.session_state.filters[1], applied[0])

    def test_results_follow_the_filters_without_a_button(self):
        app = self.start([])
        before = app.session_state.current['metrics']['mean_kev']
        self.widget(app.button, 'Pin to compare').click().run()
        self.widget(app.button, 'Add layer').click().run()
        app.number_input(key='thick_layer_0').set_value(1.0).run()
        self.check(app)
        self.assertGreater(app.session_state.current['metrics']['mean_kev'], before)
        self.assertEqual(app.session_state.pinned['metrics']['mean_kev'], before)

    def test_warnings_point_to_less_stray_radiation(self):
        def stray():
            shown = next(m.value for m in app.metric if m.label == 'Stray signal at detector')
            return float(shown.rstrip('%'))

        app = self.start([{'material': m, 'thickness': t} for m, t in (('Al', 1.0), ('Cu', 0.5), ('Sn', 0.5))])
        self.assertEqual(len(app.warning), 1)
        self.assertIn('Filter order', app.warning[0].value)
        before = stray()
        self.widget(app.button, 'Reorder filters').click().run()
        self.check(app)
        self.assertEqual([f['material'] for f in app.session_state.filters], ['Sn', 'Cu', 'Al'])
        self.assertLess(stray(), 0.95 * before)
        self.assertLess(before, 3.0)
        self.assertEqual(len(app.warning), 0)

        limited = stray()
        app.number_input(key='beam_width_mm').set_value(500.0).run()
        self.check(app)
        self.assertGreater(stray(), 1.5 * limited)
        self.assertIn('Beam width', app.warning[0].value)
        self.assertIn(f'to {limited:.2f}%', app.warning[0].value)
        app.number_input(key='source_to_filter_mm').set_value(850.0).run()
        self.assertIn('Filter position', app.warning[-1].value)
        # A detector moved in front of the filter must not break the page.
        app.number_input(key='source_to_det_mm').set_value(150.0).run()
        self.check(app)
        self.assertEqual(app.number_input(key='source_to_filter_mm').value, 149.0)
        app.checkbox(key='manual_cone').check().run()
        self.check(app)
        self.assertEqual(len(app.warning), 0)

    def test_order_of_copper_and_aluminum_is_not_flagged(self):
        # Simulated stray signal is the same either way.
        app = self.start([{'material': 'Al', 'thickness': 1.0}, {'material': 'Cu', 'thickness': 0.5}])
        self.assertEqual(len(app.warning), 0)

    def test_unknown_material_is_reported_and_recoverable(self):
        Path('.last_filters.json').write_text(json.dumps([{'material': 'Xx', 'thickness': 1.0}]))
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertIn("'Xx' is not an element symbol", app.error[0].value)
        app.selectbox(key='mat_sel_0').set_value('Al').run()
        self.check(app)

    def test_settings_survive_a_restart_and_hidden_widgets(self):
        app = self.start([])
        app.number_input(key='kvp').set_value(160.0).run()
        app.selectbox(key='input_option').select('225_W_spekpy_output.csv').run()
        self.check(app)
        app.selectbox(key='input_option').select('Generate from tube settings').run()
        self.assertEqual(app.number_input(key='kvp').value, 160.0)
        restarted = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
        self.check(restarted)
        self.assertEqual(restarted.number_input(key='kvp').value, 160.0)
        self.widget(restarted.button, 'Reset settings').click().run()
        self.assertEqual(restarted.number_input(key='kvp').value, 220.0)


class SettingsTests(unittest.TestCase):
    def test_defaults_follow_their_own_rules(self):
        for key, default in DEFAULTS.items():
            self.assertEqual(clean_setting(key, default), default)

    def test_bad_saved_values_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'settings.json'
            path.write_text(json.dumps({'kvp': 9999, 'anode': 'Cu', 'thick_a': 'x', 'opt_fog': 1,
                                        'distance_mm': 800, 'unknown': 1}))
            values = load_settings(path)
            self.assertEqual(values, {**DEFAULTS, 'distance_mm': 800.0})
            path.write_text('[]')
            self.assertEqual(load_settings(path), DEFAULTS)
            path.write_text('{broken')
            self.assertEqual(load_settings(path), DEFAULTS)


if __name__ == '__main__':
    unittest.main()
