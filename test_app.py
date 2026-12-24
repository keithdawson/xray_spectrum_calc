"""Headless smoke tests of the Streamlit app."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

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
        self.widget(app.selectbox, 'Anode Material').select('Mo').run()
        self.assertEqual(self.widget(app.number_input, 'Tube Voltage (kVp)').value, 50.0)
        self.widget(app.button, '🚀 Calculate Spectrum').click().run()
        self.check(app)

    def test_optimizers_and_planner_accept_custom_filters(self):
        app = self.start([{'material': 'cu', 'thickness': 0.035}, {'thickness': 1.0}])
        self.assertEqual(app.session_state.filters, [{'material': 'Cu', 'thickness': 0.035}])
        self.widget(app.checkbox, 'Optimize Additional Layer on Current Filter Stack').check()
        self.widget(app.number_input, 'Max Time Penalty (x)').set_value(10.0)
        self.widget(app.button, '🚀 Run Filter Optimizer').click().run()
        self.check(app)
        self.widget(app.button, '🚀 Run Fluorescence Optimizer').click().run()
        self.check(app)
        self.assertIn('Frame time needed', [m.label for m in app.metric])


if __name__ == '__main__':
    unittest.main()
