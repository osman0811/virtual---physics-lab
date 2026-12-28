import numpy as np

from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    theta1 = np.deg2rad(p["angle"])
    sine2 = p["n1"] * np.sin(theta1) / p["n2"]
    if abs(sine2) > 1:
        raise ValueError("Total internal reflection: no refracted ray exists for these settings.")
    theta2 = np.arcsin(sine2)
    x = np.array([0, np.sin(theta1), np.sin(theta1) + np.sin(theta2)])
    y = np.array([np.cos(theta1), 0, -np.cos(theta2)])
    return SimulationResult(
        x, y, "Position parallèle à l'interface (arbitraire)",
        "Distance normale à l'interface (arbitraire)", "Réfraction de la lumière",
        {"Angle incident (°)": np.full(3, p["angle"]),
         "Angle réfracté (°)": np.full(3, np.rad2deg(theta2))},
        "n₁ sin(θ₁) = n₂ sin(θ₂)",
        "Angles measured from the normal; the interface is at y = 0.",
    )


EXPERIMENT = Experiment(
    "refraction", "Réfraction (loi de Snell)", "Refraction (Snell's law)", "◇",
    "Visualiser un rayon lumineux à l'interface entre deux milieux.",
    "Visualize a light ray at the boundary between two media.",
    [
        Parameter("n1", "Indice du milieu 1 (n₁)", "Medium 1 refractive index (n₁)", 1, 0.1, 3, 0.01),
        Parameter("n2", "Indice du milieu 2 (n₂)", "Medium 2 refractive index (n₂)", 1.5, 0.1, 3, 0.01),
        Parameter("angle", "Angle incident (°)", "Incident angle (°)", 40, 0, 89, 1),
    ],
    simulate, "Optique", "Optics",
)
