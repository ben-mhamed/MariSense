
import numpy as np


class ResidenceTracker:

    def __init__(self, population_size):

        self.inside = np.zeros(
            population_size,
            dtype=bool
        )

        self.entry_times = np.full(
            population_size,
            np.nan
        )

        self.left_censored = np.zeros(
            population_size,
            dtype=bool
        )

        self.completed_durations = []

        self.total_entries = 0

        self.total_exits = 0

        self.initialized = False

    def update(self, inside_now, time):

        inside_now = np.asarray(
            inside_now,
            dtype=bool
        )

        if not self.initialized:

            self.inside[:] = inside_now

            self.entry_times[
                inside_now
            ] = time

            # These larvae entered before
            # observation began.
            self.left_censored[
                inside_now
            ] = True

            self.initialized = True

            return

        entered = (
            inside_now & ~self.inside
        )

        exited = (
            ~inside_now & self.inside
        )

        self.entry_times[entered] = time

        self.left_censored[entered] = False

        complete = (
            exited & ~self.left_censored
        )

        durations = (
            time - self.entry_times[complete]
        )

        self.completed_durations.extend(
            durations.tolist()
        )

        self.entry_times[exited] = np.nan

        self.left_censored[exited] = False

        self.total_entries += int(
            entered.sum()
        )

        self.total_exits += int(
            exited.sum()
        )

        self.inside[:] = inside_now

    def summary(self):

        durations = np.asarray(
            self.completed_durations
        )

        return {
            "entries": self.total_entries,
            "exits": self.total_exits,
            "completed_visits": len(durations),

            "mean_residence_s": (
                float(durations.mean())
                if len(durations)
                else None
            ),

            "median_residence_s": (
                float(np.median(durations))
                if len(durations)
                else None
            ),

            "unfinished_visits": int(
                self.inside.sum()
            )
        }
