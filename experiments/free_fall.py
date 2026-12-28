import numpy as np
from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    g, h, v, duration = p["g"], p["height"], p["velocity"], p["duration"]
    t = np.linspace(0, duration, 600)
    y = np.maximum(h + v*t - 0.5*g*t*t, 0)
    velocity = v - g*t
    return SimulationResult(t, y, "Temps (s)", "Hauteur (m)", "Chute libre",
        {"Vitesse (m/s)": velocity, "Accélération (m/s²)": np.full_like(t, -g)},
        "y(t) = h0 + v0 t - 0.5 g t²")


EXPERIMENT = Experiment("free_fall", "Chute libre", "Free fall", "⬇",
    "Étudier la hauteur, la vitesse et l'accélération d'un corps en chute.",
    "Study height, velocity and acceleration of a falling object.",
    [Parameter("height","Hauteur initiale h₀","Initial height",20,0,1000,0.5),
     Parameter("velocity","Vitesse initiale v₀","Initial velocity",0,-100,100,0.5),
     Parameter("g","Accélération g","Gravity",9.81,0.01,30,0.01),
     Parameter("duration","Durée","Duration",3,0.1,60,0.1)], simulate)
