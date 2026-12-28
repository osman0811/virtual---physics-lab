import numpy as np

from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    x = np.linspace(0, p["length"], 800)
    wave1 = p["amplitude1"] * np.sin(p["k1"] * x + p["phase1"])
    wave2 = p["amplitude2"] * np.sin(p["k2"] * x + p["phase2"])
    return SimulationResult(
        x, wave1 + wave2, "Position x (m)", "Déplacement (m)",
        "Interférences de deux ondes",
        {"Onde 1 (m)": wave1, "Onde 2 (m)": wave2},
        "y(x) = A₁ sin(k₁x+φ₁) + A₂ sin(k₂x+φ₂)",
    )


EXPERIMENT = Experiment(
    "interference", "Interférences d'ondes", "Wave interference", "∿",
    "Superposer deux ondes sinusoïdales et repérer interférences constructives ou destructives.",
    "Superpose two sinusoidal waves and observe constructive or destructive interference.",
    [
        Parameter("amplitude1", "Amplitude A₁ (m)", "Amplitude A₁ (m)", 1, 0, 10, 0.1),
        Parameter("amplitude2", "Amplitude A₂ (m)", "Amplitude A₂ (m)", 1, 0, 10, 0.1),
        Parameter("k1", "Nombre d'onde k₁ (rad/m)", "Wave number k₁ (rad/m)", 2, 0.01, 30, 0.1),
        Parameter("k2", "Nombre d'onde k₂ (rad/m)", "Wave number k₂ (rad/m)", 2.2, 0.01, 30, 0.1),
        Parameter("phase1", "Phase φ₁ (rad)", "Phase φ₁ (rad)", 0, -6.28, 6.28, 0.1),
        Parameter("phase2", "Phase φ₂ (rad)", "Phase φ₂ (rad)", 0, -6.28, 6.28, 0.1),
        Parameter("length", "Longueur (m)", "Length (m)", 20, 0.1, 100, 0.1),
    ],
    simulate, "Ondes", "Waves",
)
