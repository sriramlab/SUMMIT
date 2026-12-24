"""Synthetic repeated readings and dense (float64) oracles for summit.longitudinal (no real data)."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from summit.longitudinal.covariance import Parameters, Schedule


def schedule(rng, people, *, mean_more=6.0, follow_up=3.0, sources=2, single=0.2, entry=False):
    """Irregular readings: a fifth of the people have one; the first reading is at time 0. ``entry``: with starting times."""
    n = 1 + np.where(rng.random(people) < single, 0, rng.poisson(mean_more, people))
    start = np.r_[0, np.cumsum(n)]
    person = np.repeat(np.arange(people), n)
    since = rng.uniform(0, 1, start[-1]) * rng.uniform(0.2, 1, people)[person] * follow_up
    since[start[:-1]] = 0.0
    since = since[np.lexsort((since, person))]
    return Schedule(start, since, rng.integers(0, sources, start[-1]), sources, rng.normal(size=people) if entry else None)


def functions(s: Schedule):
    """The functions of time (1, s and, with starting times, b) at every reading."""
    return np.column_stack([np.ones(s.readings), s.since] + ([] if s.entry is None else [s.entry[s.person]]))


def process(rng, s: Schedule, serial, tau):
    """The stationary serially correlated part of each reading (exponential correlation)."""
    lag = np.diff(s.since, prepend=0.0)
    rho = np.exp(-np.maximum(lag, 0) / tau)
    rho[s.start[:-1]] = 0.0
    step = np.sqrt(serial * (1 - rho ** 2)) * rng.normal(size=s.readings)
    scale = np.cumsum(np.log(np.where(rho > 0, rho, 1.0)))
    out = np.empty(s.readings)
    for a, b in zip(s.start[:-1], s.start[1:]):             # x_k = rho_k x_(k-1) + e_k, by person
        g = np.exp(scale[a:b] - scale[a])
        out[a:b] = g * np.cumsum(step[a:b] / g) if g[-1] > 1e-200 else lfilter([1.0], [1.0], step[a:b])
    return out


def noise(rng, s: Schedule, p: Parameters):
    e = rng.normal(size=s.readings) * np.sqrt(p.noise[s.source])
    return e + (process(rng, s, p.serial, p.tau) if p.serial > 0 else 0.0)


def dense_covariance(s: Schedule, p: Parameters):
    """V of every person, block by block, from its definition."""
    out, every = [], functions(s)
    for a, b in zip(s.start[:-1], s.start[1:]):
        t, F = s.since[a:b], every[a:b]
        V = F @ p.D @ F.T + np.diag(p.noise[s.source[a:b]])
        if p.serial > 0:
            V += p.serial * np.exp(-np.abs(t[:, None] - t) / p.tau)
        out.append(V)
    return out
