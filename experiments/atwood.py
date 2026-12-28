import numpy as np

from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    m1, m2, g = p["mass1"], p["mass2"], p["g"]
    acceleration = g * (m2 - m1) / (m1 + m2)
    tension = 2 * m1 * m2 * g / (m1 + m2)
    t = np.linspace(0, p["duration"], 600)
    displacement = p["velocity"] * t + 0.5 * acceleration * t**2
    velocity = p["velocity"] + acceleration * t
    return SimulationResult(
        t, displacement, "Temps (s)", "Déplacement (m)", "Machine d'Atwood",
        {"Vitesse (m/s)": velocity,
         "Accélération (m/s²)": np.full_like(t, acceleration),
         "Tension (N)": np.full_like(t, tension)},
        "a = g(m₂-m₁)/(m₁+m₂)  |  T = 2m₁m₂g/(m₁+m₂)",
    )


EXPERIMENT = Experiment(
    "atwood", "Machine d'Atwood", "Atwood machine", "⚖",
    "Étudier l'accélération et la tension de deux masses reliées par un fil idéal.",
    "Study the acceleration and string tension of two masses joined by an ideal string.",
    [
        Parameter("mass1", "Masse m₁ (kg)", "Mass m₁ (kg)", 1, 0.01, 100, 0.01),
        Parameter("mass2", "Masse m₂ (kg)", "Mass m₂ (kg)", 2, 0.01, 100, 0.01),
        Parameter("velocity", "Vitesse initiale (m/s)", "Initial velocity (m/s)", 0, -20, 20, 0.1),
        Parameter("g", "Gravité g (m/s²)", "Gravity g (m/s²)", 9.81, 0.01, 30, 0.01),
        Parameter("duration", "Durée (s)", "Duration (s)", 3, 0.1, 30, 0.1),
    ],
    simulate, "Mécanique", "Mechanics",
)
