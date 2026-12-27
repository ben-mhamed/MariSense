"""Headless render job (runs inside Blender).

    blender -b --factory-startup -P jobs/render_job.py -- --run default [--out DIR]
            [--seconds S] [--max-frames N] [--no-probe] [--no-cameras] [--all-phases]
            [--show_labels] [--overlay-every N] [--labels-only]

Warm-up (probe parked) -> measuring cycle -> Diapason frames at the rig fps (imaging phases
only, unless --all-phases; the fixed chamber always images) and colour-camera frames at their
fps. Writes PNG frames and run.json (resolved scenario + per-frame time and probe pose). Probe and
chamber frames are labelled with larva bounding boxes: annotations.json (COCO) and one YOLO txt
next to each PNG. With `render: {tile: [W, H]}` in the run file, each of these images is also cut into
overlapping tiles with their own labels: tiles/ and annotations_tiles.json. With `tile_count: N` as well,
only N random tiles of each image are saved, as the probe images of the run (probe/000000.png, ...).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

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
    ap.add_argument("--show_labels", "--show-labels", action="store_true",
                    help="also save every probe image (and tile) with the larva boxes drawn on it, in <out>/overlays")
    ap.add_argument("--overlay-every", type=int, default=0, metavar="N",
                    help="like --show_labels, but only for every N-th probe image, without its tiles")
    ap.add_argument("--labels-only", action="store_true",
                    help="replay the run and label the probe PNGs already in --out, without rendering; "
                         "use the same run settings as for the render")
    args = ap.parse_args(argv)
    if args.labels_only and args.no_probe:
        ap.error("--labels-only cannot be combined with --no-probe")
    if args.show_labels and not args.overlay_every:
        args.overlay_every = 1
    return args


def write_tiles(out: Path, k: int, rel: str, dn, probe_r, labels, rec: dict, overlay: bool):
    """Cut image `rel` into tiles/NNNNNN_rR_cC.png and label them."""
    from marisense_sim.core.annotate import draw_boxes
    from marisense_sim.core.pngio import write_png
    for old in [*(out / "tiles").glob(f"{k:06d}_r*_c*.*"), *(out / "overlays/tiles").glob(f"{k:06d}_r*_c*.png")]:
        old.unlink()                      # tiles of an earlier job, maybe of another size
    (out / "tiles").mkdir(exist_ok=True)
    w, h = probe_r.tile
    jobs = []
    for t in probe_r.tiles:
        u, v = t.origin
        name, img, boxes = f"{k:06d}_r{t.row}_c{t.col}", dn[v:v + h, u:u + w], probe_r.tile_boxes[t]
        labels.add(f"tiles/{name}.png", boxes, {**rec, "source": rel, "tile_origin": [u, v]})
        jobs.append((out / "tiles" / f"{name}.png", img))
        if overlay:
            jobs.append((out / "overlays/tiles" / f"{name}.png", draw_boxes(img, boxes, labels.min_visible)))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: write_png(*j), jobs))


def write_random_tiles(out: Path, dn, probe_r, labels, rec: dict, overlay: bool) -> list[dict]:
    """Save the tiles of the current image as probe images; returns one frame record per tile."""
    from marisense_sim.core.annotate import draw_boxes
    from marisense_sim.core.pngio import write_png
    w, h = probe_r.tile
    recs, jobs = [], []
    for t in probe_r.tiles:
        (u, v), k = t.origin, len(labels.images)
        name, img, boxes = f"{k:06d}.png", dn[v:v + h, u:u + w], probe_r.tile_boxes[t]
        r = {**rec, "index": k, "tile_origin": [u, v], "larvae_meshed": len(boxes)}
        r["larvae_labelled"] = labels.add(f"probe/{name}", boxes, r)
        recs.append({**r, "file": f"probe/{name}"})
        jobs.append((out / "probe" / name, img))
        if overlay:
            jobs.append((out / "overlays" / name, draw_boxes(img, boxes, labels.min_visible)))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: write_png(*j), jobs))
    return recs


def main(argv):
    args = parse(argv)
    from marisense_sim.bridge.live import LiveView
    from marisense_sim.bridge.render import CameraRenderer, ProbeRenderer, read_probe_png
    from marisense_sim.bridge.scene import SceneBuilder
    from marisense_sim.core.annotate import ProbeAnnotations, draw_boxes, random_tiles
    from marisense_sim.core.pngio import write_png
    from marisense_sim.core.sim import Simulation

    sc = config.load_scenario(args.run)
    rc = sc.run
    tile_count = rc.render.tile_count
    if args.labels_only and tile_count:
        sys.exit("--labels-only needs the full images: not possible with render.tile_count")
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
    # --labels-only: the PNGs on disk decide which frames are labelled
    max_frames = 0 if args.labels_only else args.max_frames or rc.render.max_frames
    only_imaging = rc.render.only_imaging and not args.all_phases and not args.labels_only

    folder = sim.probe.folder if sim.probe and not tile_count else "probe"          # "probe" or "chamber"
    events = []          # (time, order, kind, name, index)
    if sim.probe is not None and not args.no_probe:
        fps = sim.probe.cfg.fps
        for k in range(0, int(duration * fps) + 1, max(rc.render.probe_every, 1)):
            if not args.labels_only or (out / f"{folder}/{k:06d}.png").exists():
                events.append((t_start + k / fps, 0, "probe", sim.probe_name, k))
    if not args.no_cameras and not args.labels_only:
        for name, cr in sim.cameras.items():
            fps = cr.cfg.fps
            for k in range(int(duration * fps) + 1):
                events.append((t_start + k / fps, 1, "camera", name, k))
    events.sort()
    if args.labels_only and not events:
        sys.exit(f"--labels-only: no {folder} images of this run in {out / folder}")

    probe_r = None
    cam_r = {}
    if any(e[2] == "probe" for e in events):
        probe_r = ProbeRenderer(builder, sim, samples=rc.render.probe_samples, tmp_dir=str(out),
                                tile=rc.render.tile, tile_overlap=rc.render.tile_overlap)
        (out / folder).mkdir(exist_ok=True)
    for name in {e[3] for e in events if e[2] == "camera"}:
        cam_r[name] = CameraRenderer(builder, live, sim, name, samples=rc.render.camera_samples,
                                     denoise=rc.render.camera_denoise, tmp_dir=str(out))
        (out / name).mkdir(exist_ok=True)
    print(f"setup {time.time() - t0:.1f} s; {len(events)} candidate frames over {duration:.1f} s", flush=True)

    labels = (ProbeAnnotations(out, sim, rc.render.min_visible, probe_r.tile if tile_count else None)
              if probe_r else None)
    rng = np.random.default_rng(rc.seed + 99)          # places of the random tiles
    tile_labels = (ProbeAnnotations(out, sim, rc.render.min_visible, probe_r.tile, "annotations_tiles.json")
                   if probe_r and probe_r.tiles and not tile_count else None)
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
            if tile_count:
                probe_r.tiles = random_tiles(sim.probe.cfg.resolution, probe_r.tile, tile_count, rng)
                dn, _ = probe_r.render()
                frames += write_random_tiles(out, dn, probe_r, labels, rec, overlay=bool(args.overlay_every))
                continue
            rel = f"{folder}/{k:06d}.png"
            if args.labels_only:
                probe_r.update_scene()
            else:
                dn, _ = probe_r.render(str(out / rel))
            overlay = bool(args.overlay_every) and len(labels.images) % args.overlay_every == 0
            if args.labels_only and (overlay or tile_labels):
                dn = read_probe_png(out / rel)
            if tile_labels:
                write_tiles(out, k, rel, dn, probe_r, tile_labels, rec, overlay=args.show_labels)
            if overlay:
                write_png(out / "overlays" / f"{k:06d}.png", draw_boxes(dn, probe_r.boxes, labels.min_visible))
            rec["larvae_meshed"] = probe_r.visible
            rec["larvae_inside"] = probe_r.inside
            rec["larvae_labelled"] = labels.add(rel, probe_r.boxes, rec)
            if len(labels.images) % 100 == 0:
                labels.save()
                if tile_labels:
                    tile_labels.save()
        else:
            rel = f"{name}/{k:06d}.png"
            cam_r[name].render(str(out / rel))
        rec["file"] = rel
        frames.append(rec)
        if len(frames) % 10 == 0:
            el = time.time() - t_render
            print(f"{len(frames)} frames, sim t={rec['t']:.1f}/{duration:.1f} s, {el / len(frames):.2f} s/frame",
                  flush=True)

    if labels is not None:
        labels.save()
        print(f"labels: {len(labels.annotations)} boxes in {len(labels.images)} {folder} frames -> {labels.path}", flush=True)
    if tile_labels is not None:
        tile_labels.save()
        empty = sum(not im["larvae"] for im in tile_labels.images)
        print(f"tiles: {len(tile_labels.annotations)} boxes in {len(tile_labels.images)} tiles "
              f"({empty} without larvae) -> {tile_labels.path}", flush=True)
    if args.labels_only:
        return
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
