"""Offline lap and saved-result regressions."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from MultibodyGeometryLab.lap_run import DEFAULT_TRACK, Driver, Track, simulate, check_wheels
from MultibodyGeometryLab.lap_view import read_run
from MultibodyGeometryLab.project import default_project


class LapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track = Track(DEFAULT_TRACK)

    def test_finish_unwrap_and_reverse(self):
        track = self.track
        self.assertAlmostEqual(track.length, 1224.06634, places=4)
        s, error = track.project(track.point(.05), track.length-.1)
        self.assertAlmostEqual(s, track.length+.05)
        self.assertAlmostEqual(error, 0.)
        s, _ = track.project(track.point(-.08), .1)
        self.assertAlmostEqual(s, -.08)

    def test_open_track_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"open.csv"
            path.write_text("\n".join(DEFAULT_TRACK.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):
                Track(path)

    def test_speed_profile_and_actuation(self):
        track = self.track
        driver = Driver(track, 1.53, 15., 11.5, 8.)
        self.assertEqual(driver.profile[0], driver.profile[-1])
        self.assertLessEqual(driver.profile.max(), 11.5)
        change = np.diff(driver.profile**2) / (2*np.diff(track.s))
        self.assertTrue(np.all((-4.00001 <= change) & (change <= 3.00001)))
        driver.target = 10.
        self.assertEqual(driver.propulsion(0., 0., 0.)[:2], (15., 0.))
        self.assertEqual(driver.propulsion(0., 20., 0.)[:2], (-15., 0.))

    def test_short_multibody_run_and_partial_read(self):
        stream = io.StringIO()
        args = SimpleNamespace(max_speed=11.5, lateral=8., timeout=.06, width=3.)
        self.assertEqual(simulate(default_project(), self.track, args, stream), ("timeout", None))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 4)
        self.assertLess(float(rows[-1]["steer_deg"]), 0.)
        self.assertGreater(float(rows[-1]["distance_m"]), .3)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/"summary.json").write_text(json.dumps({"status": "running"}))
            np.savetxt(folder/"centerline.csv", self.track.closed_xy, delimiter=",", header="x_m,y_m")
            (folder/"telemetry.csv").write_bytes(stream.getvalue().encode()+b"0.08,1,")
            info, center, data = read_run(folder)
            self.assertEqual(info["status"], "running")
            self.assertEqual(len(data), 4)
            np.testing.assert_allclose(center, self.track.closed_xy)
            self.assertTrue((data["fz_FL_N"] > 0).all())
            (folder/"summary.json").write_text(json.dumps(vars(args)))
            (folder/"project.json").write_text(json.dumps(default_project()), encoding="utf8")
            (folder/"track.csv").write_bytes(DEFAULT_TRACK.read_bytes())
            (folder/"telemetry.csv").write_bytes(stream.getvalue().encode())
            metrics = check_wheels(folder)
            self.assertEqual(metrics["samples"], 4)
            self.assertGreater(metrics["min_hub_clearance_m"], 0.)
            self.assertTrue((folder/"wheel_offsets.csv").is_file())

    def test_finish_interpolates_and_off_track_takes_precedence(self):
        track = self.track
        args = SimpleNamespace(max_speed=11.5, lateral=8., timeout=.02, width=3.)
        for error, status in [(0., "complete"), (1.51, "off_track")]:
            samples = [(track.length-.06, 0.), (track.length+.04, error)]
            with patch.object(track, "project", side_effect=samples):
                result, lap = simulate(default_project(), track, args, io.StringIO())
            self.assertEqual(result, status)
            if status == "complete":
                self.assertAlmostEqual(lap, .012)
            else:
                self.assertIsNone(lap)


if __name__ == "__main__":
    unittest.main()
