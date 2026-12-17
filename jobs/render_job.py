"""Headless render job (runs inside Blender).

    blender -b --factory-startup -P jobs/render_job.py -- --run default [--out DIR]
            [--seconds S] [--max-frames N] [--no-probe] [--no-cameras] [--all-phases]

Warm-up (probe parked) -> measuring cycle -> Diapason frames at the rig fps (imaging phases
only, unless --all-phases) and colour-camera frames at their fps. Writes PNG frames and
run.json (resolved scenario + per-frame time and probe pose). No annotations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import marisense_sim  # noqa: E402,F401  (adds vendor/ to sys.path)
from marisense_sim.core import config  # noqa: E402


def parse(argv):
    ap = argparse.ArgumentParser(prog="render_job")
    ap.add_argument("--run", required=True, help="run preset name or run YAML path")
    ap.add_argument("--out", default=None, help="output folder (default: <render.output>/<run name>)")
    ap.add_argument("--seconds", type=float, default=0.0, help="duration after the warm-up (0 = config / one cycle)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--all-phases", action="store_true", help="also render probe frames outside the passes")
    return ap.parse_args(argv)


def main(argv):
    args = parse(argv)
    from marisense_sim.bridge.live import LiveView
    from marisense_sim.bridge.render import CameraRenderer, ProbeRenderer
    from marisense_sim.bridge.scene import SceneBuilder
    from marisense_sim.core.sim import Simulation

    sc = config.load_scenario(args.run)
    rc = sc.run
    out = Path(args.out) if args.out else (REPO / rc.render.output / rc.name)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    sim = Simulation(sc)
    print(sim.describe(), flush=True)
    sim.warmup(rc.sim.warmup_s)
    builder = SceneBuilder(sim).build()
    live = LiveView(builder, sim, display_cap=0, show_particles=False)
    sim.start_protocol()
    t_start = sim.t
    duration = args.seconds or rc.render.duration_s or (sim.probe.duration if sim.probe else 10.0)
    max_frames = args.max_frames or rc.render.max_frames
    only_imaging = rc.render.only_imaging and not args.all_phases

    events = []          # (time, order, kind, name, index)
    if sim.probe is not None and not args.no_probe:
        fps = sim.probe.cfg.fps
        for k in range(0, int(duration * fps) + 1, max(rc.render.probe_every, 1)):
            events.append((t_start + k / fps, 0, "probe", sim.probe_name, k))
    if not args.no_cameras:
        for name, cr in sim.cameras.items():
            fps = cr.cfg.fps
            for k in range(int(duration * fps) + 1):
                events.append((t_start + k / fps, 1, "camera", name, k))
    events.sort()

    probe_r = None
    cam_r = {}
    if any(e[2] == "probe" for e in events):
        probe_r = ProbeRenderer(builder, sim, samples=rc.render.probe_samples, tmp_dir=str(out))
        (out / "probe").mkdir(exist_ok=True)
    for name in {e[3] for e in events if e[2] == "camera"}:
        cam_r[name] = CameraRenderer(builder, live, sim, name, samples=rc.render.camera_samples,
                                     denoise=rc.render.camera_denoise, tmp_dir=str(out))
        (out / name).mkdir(exist_ok=True)
    print(f"setup {time.time() - t0:.1f} s; {len(events)} candidate frames over {duration:.1f} s", flush=True)

    frames = []
    t_render = time.time()
    for t, _, kind, name, k in events:
        if max_frames and len(frames) >= max_frames:
            break
        sim.advance_to(t)
        pose = sim.probe_pose()
        rec = {"t": round(sim.t - t_start, 4), "kind": kind, "rig": name, "index": k}
        if pose is not None:
            rec.update(phase=pose.kind, position=pose.position + 1, pass_index=pose.pass_index + 1,
                       depth=round(sim.tank.water_level - float(pose.origin[2]), 5),
                       probe_origin=[round(float(v), 5) for v in pose.origin], probe_yaw=round(pose.yaw, 6))
        if kind == "probe":
            if only_imaging and not pose.imaging:
                continue
            rel = f"probe/{k:06d}.png"
            probe_r.render(str(out / rel))
            rec["larvae_meshed"] = probe_r.visible
        else:
            rel = f"{name}/{k:06d}.png"
            cam_r[name].render(str(out / rel))
        rec["file"] = rel
        frames.append(rec)
        if len(frames) % 10 == 0:
            el = time.time() - t_render
            print(f"{len(frames)} frames, sim t={rec['t']:.1f}/{duration:.1f} s, {el / len(frames):.2f} s/frame",
                  flush=True)

    meta = {
        "run": config.to_dict(rc), "tank": config.to_dict(sc.tank),
        "species": {k: config.to_dict(v) for k, v in sc.species.items()},
        "rigs": {k: config.to_dict(v) for k, v in sc.rigs.items()},
        "larvae": sim.n, "warmup_s": rc.sim.warmup_s, "duration_s": duration,
        "counters": sim.counters_dict(), "frames": frames,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    for tmp in out.glob("*.exr"):
        tmp.unlink()
    print(f"done: {len(frames)} frames in {time.time() - t0:.1f} s -> {out}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    main(argv)
