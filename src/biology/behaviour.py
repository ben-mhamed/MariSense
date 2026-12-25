
import numpy as np

from src.simulation.population import (
    ACTIVE,
    DRIFT,
    BURST
)


def transition_probability(rate, dt):

    return -np.expm1(-rate * dt)


def update_behaviour(
    population,
    config,
    rng,
    dt
):

    rates = config["transition_rates"]

    old_states = population.states.copy()

    active = np.flatnonzero(
        old_states == ACTIVE
    )

    drifting = np.flatnonzero(
        old_states == DRIFT
    )

    bursting = np.flatnonzero(
        old_states == BURST
    )

    # Competing transitions from active swimming.
    drift_rate = rates["active_to_drift"]

    burst_rate = rates["active_to_burst"]

    total_rate = drift_rate + burst_rate

    if total_rate > 0:

        leave_probability = transition_probability(
            total_rate, dt
        )

        leaving = active[
            rng.random(len(active))
            < leave_probability
        ]

        choose_drift = (
            rng.random(len(leaving))
            < drift_rate / total_rate
        )

        population.states[
            leaving[choose_drift]
        ] = DRIFT

        population.states[
            leaving[~choose_drift]
        ] = BURST

    # Passive drifting to active swimming.
    probability = transition_probability(
        rates["drift_to_active"],
        dt
    )

    selected = drifting[
        rng.random(len(drifting)) < probability
    ]

    population.states[selected] = ACTIVE

    # Rapid swimming to active swimming.
    probability = transition_probability(
        rates["burst_to_active"],
        dt
    )

    selected = bursting[
        rng.random(len(bursting)) < probability
    ]

    population.states[selected] = ACTIVE
