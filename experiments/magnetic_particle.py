import numpy as np

from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    speed = p["speed_millions"] * 1e6
    charge = p["charge_e"] * 1.602176634e-19
    field = p["field"]
    mass = p["mass_protons"] * 1.67262192369e-27
    duration = p["duration_microseconds"] * 1e-6
    if charge == 0 or field == 0:
        t = np.linspace(0, duration, 700)
        x, y = speed * t, np.zeros_like(t)
        radius = np.inf
        angular_frequency = 0
    else:
        angular_frequency = abs(charge * field / mass)
        radius = speed / angular_frequency
        sign = np.sign(charge * field)
        t = np.linspace(0, min(duration, 2 * np.pi / angular_frequency), 700)
        x = radius * np.sin(angular_frequency * t)
        y = sign * radius * (np.cos(angular_frequency * t) - 1)
    velocity = np.full_like(t, speed)
    return SimulationResult(
        x, y, "Position x (m)", "Position y (m)", "Particule chargée dans un champ magnétique",
        {"Temps (s)": t, "Vitesse (m/s)": velocity,
         "Rayon de Larmor (m)": np.full_like(t, radius)},
        "r = mv/|qB|  |  F = q(v × B)",
    )


EXPERIMENT = Experiment(
    "magnetic_particle", "Particule dans un champ magnétique", "Charged particle in a magnetic field", "🧲",
    "Visualiser la trajectoire circulaire d'une particule chargée dans un champ uniforme.",
    "Visualize the circular path of a charged particle in a uniform magnetic field.",
    [
        Parameter("mass_protons", "Masse (unités de proton)", "Mass (proton masses)", 1, 0.01, 100, 0.1),
        Parameter("charge_e", "Charge (unités e)", "Charge (units of e)", 1, -100, 100, 0.1),
        Parameter("speed_millions", "Vitesse (10⁶ m/s)", "Speed (10⁶ m/s)", 0.1, 0, 100, 0.1),
        Parameter("field", "Champ B (T)", "Magnetic field B (T)", 0.01, -10, 10, 0.001),
        Parameter("duration_microseconds", "Durée (μs)", "Duration (μs)", 1, 0.01, 1000, 0.1),
    ],
    simulate, "Magnétisme", "Magnetism",
)
