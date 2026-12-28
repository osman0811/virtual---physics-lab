import numpy as np
from scipy.integrate import solve_ivp

from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    t = np.linspace(0, p["duration"], 700)

    def rhs(_, state):
        x1, v1, x2, v2 = state
        a1 = (-p["k"] * x1 + p["kc"] * (x2 - x1)) / p["mass"]
        a2 = (-p["k"] * x2 - p["kc"] * (x2 - x1)) / p["mass"]
        return [v1, a1, v2, a2]

    solution = solve_ivp(
        rhs, (0, p["duration"]), [p["x10"], 0, p["x20"], 0],
        t_eval=t, rtol=1e-8, atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    x1, v1, x2, v2 = solution.y
    energy = (
        0.5 * p["mass"] * (v1**2 + v2**2)
        + 0.5 * p["k"] * (x1**2 + x2**2)
        + 0.5 * p["kc"] * (x2 - x1) ** 2
    )
    return SimulationResult(
        t, x1, "Temps (s)", "Position x₁ (m)", "Oscillateurs couplés",
        {"Position x₂ (m)": x2, "Vitesse x₁ (m/s)": v1,
         "Vitesse x₂ (m/s)": v2, "Énergie totale (J)": energy},
        "m x₁'' = -k x₁ + kᶜ(x₂-x₁);  m x₂'' = -k x₂ - kᶜ(x₂-x₁)",
    )


EXPERIMENT = Experiment(
    "coupled_oscillators", "Oscillateurs couplés", "Coupled oscillators", "↔",
    "Observer l'échange d'énergie entre deux masses reliées par un ressort.",
    "Observe energy exchange between two masses connected by a coupling spring.",
    [
        Parameter("mass", "Masse m (kg)", "Mass m (kg)", 1, 0.01, 100, 0.01),
        Parameter("k", "Raideur k (N/m)", "Spring stiffness k (N/m)", 4, 0.01, 100, 0.1),
        Parameter("kc", "Couplage kᶜ (N/m)", "Coupling kᶜ (N/m)", 2, 0, 100, 0.1),
        Parameter("x10", "Position initiale x₁ (m)", "Initial position x₁ (m)", 0.5, -10, 10, 0.01),
        Parameter("x20", "Position initiale x₂ (m)", "Initial position x₂ (m)", 0, -10, 10, 0.01),
        Parameter("duration", "Durée (s)", "Duration (s)", 15, 0.1, 120, 0.1),
    ],
    simulate, "Oscillations", "Oscillations",
)
