"""Runtime objects of the live session (not stored in the .blend file)."""
from __future__ import annotations


class Runtime:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sim = None
        self.builder = None
        self.live = None
        self.scenario = None          # run dict used for the current build
        self.probe_renderer = None
        self.cam_renderers = {}
        self.running = False
        self.wall_fps = 0.0
        self.realtime = 0.0           # simulated seconds per wall second
        self.batch = None             # subprocess.Popen of the last batch job
        self.batch_out = ""

    @property
    def ready(self) -> bool:
        return self.sim is not None and self.builder is not None


STATE = Runtime()
