import unittest

from MultibodyGeometryLab.dynamics_settings import brake_pressure_and_torque, default_brakes
from MultibodyGeometryLab.project import default_project, validate


class BrakeSettingsTests(unittest.TestCase):
    def test_legacy_project_loads_with_zero_pedal_force(self):
        project = default_project()
        del project["dynamics"]["brakes"]
        brakes = validate(project)["dynamics"]["brakes"]
        for _, pressure, torque in brake_pressure_and_torque(brakes).values():
            self.assertEqual((pressure, torque), (0., 0.))

    def test_balance_bar_and_opposed_piston_count_set_wheel_torque(self):
        brakes = default_brakes()
        brakes.update(pedal_force_n=200., pedal_ratio=5., balance_front_percent=60.)
        brakes["front"].update(master_area_mm2=300., piston_area_mm2=500., piston_count=6,
                               disc_radius_mm=100., pad_friction=.4)
        brakes["rear"].update(master_area_mm2=400., piston_area_mm2=400., piston_count=2,
                              disc_radius_mm=80., pad_friction=.5)
        project = default_project()
        project["dynamics"]["brakes"] = brakes
        settings = validate(project)["dynamics"]["brakes"]
        results = brake_pressure_and_torque(settings)
        self.assertEqual(results["front"], (3000., 2., 240.))
        self.assertEqual(results["rear"], (800., 1., 32.))

    def test_rejects_odd_piston_count(self):
        project = default_project()
        project["dynamics"]["brakes"]["rear"]["piston_count"] = 3
        with self.assertRaisesRegex(ValueError, "偶數"):
            validate(project)
