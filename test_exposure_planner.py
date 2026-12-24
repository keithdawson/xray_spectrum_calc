import unittest

import numpy as np

from ct_physics import attenuation_exponent
from exposure_planner import parse_filter_stack, plan_exposure, signal_per_mas

SOURCE = dict(kvp=120, th=12, targ='W', dk=.5, tube_window='None', scint_mat='Gadox', scint_thick=.2)


class ExposurePlannerTests(unittest.TestCase):
    def reference(self, **changes):
        return {'filters': parse_filter_stack('Cu 0.5, Al 1'), 'distance_mm': 800.0,
                'current_ua': 100.0, 'frame_ms': 200.0, 'level': 0.6, **changes}

    def test_parse_filter_stack(self):
        self.assertEqual(parse_filter_stack('cu .25mm; Al 1 mm'),
                         [{'material': 'Cu', 'thickness': 0.25}, {'material': 'Al', 'thickness': 1.0}])
        self.assertEqual(parse_filter_stack('  '), [])
        for bad in ('Cu', 'Zz 1', '0.5', 'Cu -1'):
            with self.assertRaises(ValueError):
                parse_filter_stack(bad)

    def test_same_technique_reproduces_reference_and_scales_linearly(self):
        reference = self.reference()
        same = plan_exposure(reference, reference, 0.6, **SOURCE)
        self.assertAlmostEqual(same['frame_ms'], 200.0)
        self.assertAlmostEqual(same['level_at_reference_time'], 0.6)
        doubled = plan_exposure(reference, {**reference, 'current_ua': 200.0}, 0.3, **SOURCE)
        self.assertAlmostEqual(doubled['frame_ms'], 50.0)

    def test_distance_follows_inverse_square_and_air(self):
        # 5 mm Al removes the photons below 20 keV, which bounds the air loss.
        filters = parse_filter_stack('Al 5')
        near = signal_per_mas(filters, 500.0, **SOURCE)
        far = signal_per_mas(filters, 1000.0, **SOURCE)
        extra_air = np.exp(-attenuation_exponent('Air', np.array([20.0, 120.0]), 500.0))
        self.assertGreater(far * 4 / near, extra_air[0])
        self.assertLess(far * 4 / near, extra_air[1])

    def test_more_filtration_needs_longer_frames_and_bad_input_is_rejected(self):
        reference = self.reference()
        thicker = {**reference, 'filters': parse_filter_stack('Cu 1, Al 1')}
        self.assertGreater(plan_exposure(reference, thicker, 0.6, **SOURCE)['frame_ms'], 200.0)
        with self.assertRaises(ValueError):
            plan_exposure(self.reference(level=0.0), thicker, 0.6, **SOURCE)


if __name__ == '__main__':
    unittest.main()
