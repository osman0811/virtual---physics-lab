import numpy as np
from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    g, v, angle = p["g"], p["velocity"], np.deg2rad(p["angle"])
    vx, vy = v*np.cos(angle), v*np.sin(angle)
    duration = 2*vy/g if vy > 0 else 0.1
    t = np.linspace(0, duration, 600)
    x, y = vx*t, np.maximum(vy*t - 0.5*g*t*t, 0)
    return SimulationResult(x, y, "Distance (m)", "Hauteur (m)", "Mouvement projectile",
        {"Temps (s)": t, "Vx (m/s)": np.full_like(t,vx), "Vy (m/s)": vy-g*t},
        "x(t)=v0 cos(θ)t  |  y(t)=v0 sin(θ)t - 0.5gt²")


EXPERIMENT = Experiment("projectile","Mouvement projectile","Projectile motion","🚀",
 "Comparer trajectoire, vitesse horizontale et vitesse verticale.",
 "Compare trajectory, horizontal and vertical velocity.",
 [Parameter("velocity","Vitesse initiale","Initial velocity",20,0.01,300,0.5),
  Parameter("angle","Angle","Angle",45,1,89,1),
  Parameter("g","Accélération g","Gravity",9.81,0.01,30,0.01)], simulate)
