"""Offline closed-loop lap using the same moving rack and rigid chassis as the Tk tests."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from .deformable import build_dynamics_model
from .geometry import build_vehicle
from .project import default_project, load_project
from .solver import WHEEL
from .rigid_body import (_RigidChassisEquation, _inertia, _rates, _angles_deg,
                         ORIENTATION, SPIN, VELOCITY, STEER_ANGLE, rk4_step)

ROOT = Path(__file__).resolve().parent
DEFAULT_TRACK = ROOT / "lap_track.csv"
PERIOD = .02


class Track:
    def __init__(self, path):
        points, lengths, curves = [], [], []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                start, end = [np.array([float(row[key + axis]) for axis in ("_X", "_Y")])
                              for key in ("Start", "End")]
                length = float(row["length"])
                if length <= 0 or (points and np.linalg.norm(start - previous) > .01):
                    raise ValueError("賽道分段長度或銜接錯誤")
                n = max(2, int(np.ceil(length / .15)))
                fraction = np.linspace(0, 1, n + 1)
                if row["Type"] == "ARC":
                    center = np.array([float(row["Center_X"]), float(row["Center_Y"])])
                    k = {"Clockwise": -1, "Counterclockwise": 1}[row["Direction"]] / float(row["Radius"])
                    phase = np.arctan2(*(start - center)[::-1]) + k * length * fraction
                    xy = center + np.column_stack((np.cos(phase), np.sin(phase))) / abs(k)
                elif row["Type"] == "LINE":
                    k = 0.
                    xy = start + fraction[:, None] * (end - start)
                else:
                    raise ValueError(row["Type"])
                if (not np.isfinite(xy).all() or not np.isfinite(end).all()
                        or np.linalg.norm(xy[0] - start) > .01 or np.linalg.norm(xy[-1] - end) > .01
                        or (not k and abs(np.linalg.norm(end-start) - length) > .01)):
                    raise ValueError("賽道終點座標不符")
                points.extend(xy[:-1])
                lengths.extend([length / n] * n)
                curves.extend([k] * n)
                previous = end
        if not points or np.linalg.norm(previous - points[0]) > .01:
            raise ValueError("賽道未閉合")
        self.xy = np.array(points)
        self.delta = np.roll(self.xy, -1, axis=0) - self.xy
        self.s = np.r_[0., np.cumsum(lengths)]
        self.length = self.s[-1]
        self.curves = np.array(curves)
        self.closed_xy = np.vstack((self.xy, self.xy[0]))

    def point(self, s):
        return np.array([np.interp(s % self.length, self.s, a) for a in self.closed_xy.T])

    def project(self, xy, previous):
        # Keep the search local so nearby branches cannot give a false lap.
        index = np.searchsorted(self.s, previous % self.length) - 1
        ids = (index + np.arange(-16, 17)) % len(self.xy)
        d = self.delta[ids]
        offset = xy - self.xy[ids]
        f = np.clip((d * offset).sum(1) / (d * d).sum(1), 0., 1.)
        residual = offset - f[:, None] * d
        dist = np.linalg.norm(residual, axis=1)
        j = dist.argmin()
        i = ids[j]
        station = self.s[i] + f[j] * (self.s[i+1] - self.s[i])
        station += round((previous - station) / self.length) * self.length
        return station, np.copysign(dist[j], d[j, 0]*offset[j, 1] - d[j, 1]*offset[j, 0])


class Driver:
    # Pure pursuit in the direction of travel with a second-order rack actuator.
    preset = "lap"
    angle = 32.
    road = None
    rolling_resistance = .015

    def __init__(self, track, wheelbase, limit, max_speed, lateral):
        self.track, self.wheelbase, self.limit = track, wheelbase, limit
        v2 = np.minimum(max_speed**2, lateral / np.maximum(abs(track.curves), 1e-6))
        n = len(v2)
        ds = np.diff(track.s)
        # Two periodic passes propagate entry/exit limits through the timing line.
        # v_out^2 = v_in^2 + 2*a*ds, with +3 m/s² and -4 m/s².
        for i in range(2*n):
            a, b = i % n, (i+1) % n
            v2[b] = min(v2[b], v2[a] + 6 * ds[a])
        for i in reversed(range(2*n)):
            a, b = i % n, (i+1) % n
            v2[a] = min(v2[a], v2[b] + 8 * ds[a])
        self.profile = np.sqrt(np.r_[v2, v2[0]])

    def update(self, state, s):
        speed = np.linalg.norm(state[VELOCITY][:2])
        lookahead = 1.55 + .17*speed + .38*max(speed-8., 0.)
        goal = self.track.point(s + lookahead) - state[:2]
        vx, vy = state[VELOCITY][:2]
        lateral = (vx*goal[1] - vy*goal[0]) / max(.1, speed)
        self.steer = np.clip(np.degrees(np.arctan2(2*self.wheelbase*lateral, goal @ goal)), -self.angle, self.angle)
        self.target = min(np.interp((s + t*speed) % self.track.length, self.track.s, self.profile)
                          for t in (0., .18))

    def steering_acceleration(self, time, position, velocity, angle, rate):
        return 625 * (self.steer - angle) - 50 * rate

    def propulsion(self, time, speed, integral):
        error = self.target - speed
        request = 12*error + 5*integral
        return np.clip(request, -self.limit, self.limit), error if abs(request) < self.limit else 0., self.target


def make_equation(project, track, args):
    settings = project["dynamics"]
    vehicle = project["geometry"]["vehicle"]
    model = build_dynamics_model(build_vehicle(project), vehicle, settings)
    driver = Driver(track, vehicle["wheelbase"], settings["drive"]["torque_nm"], args.max_speed, args.lateral)
    eq = _RigidChassisEquation(model, vehicle["mass"], _inertia(settings), "all", 0., .25,
                               drive_settings=settings["drive"], aero_settings=settings["aero"],
                               driver=driver)
    return eq


def simulate(project, track, args, stream):
    eq = make_equation(project, track, args)
    driver = eq.maneuver
    state = np.zeros(28)
    state[:2] = track.xy[0]
    tangent = track.delta[0] + track.delta[-1]
    yaw = np.arctan2(tangent[1], tangent[0])
    state[3], state[6] = np.cos(yaw/2), np.sin(yaw/2)
    state[7:9] = driver.profile[0] * tangent / np.linalg.norm(tangent)
    state[SPIN] = driver.profile[0] / eq.drive.radius
    writer = csv.writer(stream)
    writer.writerow(["time_s","distance_m","x_m","y_m","error_m","speed_kmh","target_kmh",
                     "steer_deg","command_nm","roll_deg","pitch_deg","yaw_deg","yaw_rate_rad_s",
                     *[f"fz_{name}_N" for name in eq.names], *[f"travel_{name}_mm" for name in eq.names]])
    t = s = 0.
    for frame in range(int(args.timeout/PERIOD)+1):
        previous = s
        s, error = track.project(state[:2], s)
        driver.update(state, s)
        ev = eq.evaluate(state, t)
        speed = np.linalg.norm(state[VELOCITY][:2])
        writer.writerow([t,s,*state[:2],error,speed*3.6,driver.target*3.6,state[STEER_ANGLE],
                         ev.drive_sample.test_torque_request_nm,*_angles_deg(ev.rotation),state[12],
                         *ev.tire_forces,*(1000*state[13:21:2])])
        if frame % 50 == 0:
            stream.flush()
            print(f"{t:.1f} s  {s:.1f}/{track.length:.1f} m  {speed*3.6:.1f} km/h  offset {error:.3f} m", flush=True)
        if abs(error) > args.width/2:
            return "off_track", None
        if previous < track.length <= s and state[7:9] @ tangent > 0:
            return "complete", t - PERIOD*(s-track.length)/(s-previous)
        if frame == int(args.timeout/PERIOD):
            break
        end = (frame+1)*PERIOD
        while t < end - 1e-9:
            dt = min(end-t, ev.step_limit, .002)
            if dt < 1e-8:
                raise RuntimeError("積分步長太小")
            state = rk4_step(eq.rates, state, t, dt, _rates(state, ev))
            state[ORIENTATION] /= np.linalg.norm(state[ORIENTATION])
            t += dt
            if t < end - 1e-9:
                ev = eq.evaluate(state, t)
    return "timeout", None


def check_wheels(folder):
    """Reconstruct the four hub paths from the recorded rack angle and wheel travel."""
    from types import SimpleNamespace

    info = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    project = load_project(folder/"project.json")
    track = Track(folder/"track.csv")
    eq = make_equation(project, track, SimpleNamespace(**info))
    data = np.genfromtxt(folder/"telemetry.csv", names=True, delimiter=",", ndmin=1)
    paths = list(eq.paths)
    errors = np.empty((len(data), len(paths)))
    for i, row in enumerate(data):
        roll, pitch, yaw = np.radians([row["roll_deg"], row["pitch_deg"], row["yaw_deg"]])
        cr, cp, cy = np.cos([roll, pitch, yaw])
        sr, sp, sy = np.sin([roll, pitch, yaw])
        # Horizontal rows of Rz(yaw) Ry(pitch) Rx(roll).
        rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                             [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr]])
        for j, solver in enumerate(eq.solvers):
            rack = eq.steer_map[0](row["steer_deg"]) if solver.geometry.axle == "front" else 0.
            travel = row[f"travel_{eq.names[j]}_mm"] / 1000
            paths[j] = solver.wheel_travel(travel, paths[j], rack=rack)
            hub = rotation @ (paths[j].position[WHEEL] - eq.pivot) + [row["x_m"], row["y_m"]]
            _, errors[i,j] = track.project(hub, row["distance_m"])
    np.savetxt(folder/"wheel_offsets.csv", np.column_stack((data["time_s"], errors)),
               header="time_s," + ",".join(f"{w}_m" for w in eq.names), delimiter=",", comments="")
    zero = np.column_stack([data[f"fz_{w}_N"] <= 0 for w in eq.names])
    peak = np.unravel_index(abs(errors).argmax(), errors.shape)
    clearance = info["width"]/2 - abs(errors[peak])
    metrics = {
        "max_hub_offset_m": abs(errors[peak]), "min_hub_clearance_m": clearance,
        "limiting_wheel": eq.names[peak[1]], "limiting_time_s": data["time_s"][peak[0]],
        "zero_load_samples": {name: int(zero[:,j].sum()) for j,name in enumerate(eq.names)},
        "any_zero_load_samples": int(zero.any(axis=1).sum()), "samples": len(data),
        "max_speed_kmh": data["speed_kmh"].max(), "max_abs_error_m": abs(data["error_m"]).max(),
    }
    (folder/"checks.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", type=Path, default=DEFAULT_TRACK)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--width", type=float, default=3.)
    parser.add_argument("--max-speed", type=float, default=11.5)
    parser.add_argument("--lateral", type=float, default=8.)
    parser.add_argument("--timeout", type=float, default=240.)
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in (args.width,args.max_speed,args.lateral,args.timeout)):
        parser.error("limits must be positive and finite")
    folder = ROOT / "lap_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    info = dict(vars(args), status="running", period_s=PERIOD,
                steer_limit_deg=Driver.angle, rolling_resistance=Driver.rolling_resistance)
    def save():
        temp = folder/"summary.tmp"
        temp.write_text(json.dumps(info, default=str, ensure_ascii=False, indent=2), encoding="utf8")
        temp.replace(folder/"summary.json")
    save()
    try:
        project = load_project(args.project) if args.project else default_project()
        shutil.copyfile(args.track, folder/"track.csv")
        track = Track(folder/"track.csv")
        info["length_m"] = track.length
        np.savetxt(folder/"centerline.csv", track.closed_xy, delimiter=",", header="x_m,y_m", comments="")
        (folder/"project.json").write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf8")
        save()
        with (folder/"telemetry.csv").open("w", newline="") as stream:
            status, lap = simulate(project, track, args, stream)
        info.update(status=status, lap_time_s=lap)
    except BaseException as exc:
        info.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", reason=repr(exc))
        raise
    finally:
        save()
    print(f"Lap time: {lap:.3f} s" if lap is not None else f"Lap incomplete: {status}")
    if status == "complete":
        print("Checking wheel paths...", flush=True)
        print(check_wheels(folder))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
