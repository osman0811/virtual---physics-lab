import numpy as np

from .base import Experiment, Parameter, SimulationResult


COULOMB_CONSTANT = 8.9875517923e9


def simulate(p):
    if p["rmin"] >= p["rmax"]:
        raise ValueError("Maximum separation must be greater than minimum separation.")
    distance = np.linspace(p["rmin"], p["rmax"], 700)
    force = COULOMB_CONSTANT * p["q1"] * p["q2"] / distance**2
    return SimulationResult(
        distance, force, "Distance r (m)", "Force F (N)",
        "Force électrostatique (loi de Coulomb)",
        {"Champ de q₁ (N/C)": COULOMB_CONSTANT * p["q1"] / distance**2},
        "F = kₑ q₁ q₂ / r²",
    )


EXPERIMENT = Experiment(
    "coulomb", "Loi de Coulomb", "Coulomb's law", "⊕",
    "Étudier l'attraction ou la répulsion entre deux charges ponctuelles.",
    "Study attraction or repulsion between two point charges.",
    [
        Parameter("q1", "Charge q₁ (μC)", "Charge q₁ (μC)", 1, -100, 100, 0.1),
        Parameter("q2", "Charge q₂ (μC)", "Charge q₂ (μC)", -1, -100, 100, 0.1),
        Parameter("rmin", "Distance minimale (m)", "Minimum distance (m)", 0.1, 0.001, 100, 0.01),
        Parameter("rmax", "Distance maximale (m)", "Maximum distance (m)", 2, 0.01, 200, 0.1),
    ],
    lambda p: _simulate_microcoulombs(p), "Électricité", "Electricity",
)


def _simulate_microcoulombs(p):
    converted = dict(p)
    converted["q1"] *= 1e-6
    converted["q2"] *= 1e-6
    return simulate(converted)
