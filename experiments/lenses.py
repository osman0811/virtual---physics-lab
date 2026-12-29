import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    if abs(p["focal"]-0)<1e-9: raise ValueError("Focale non nulle requise.")
    denominator = 1 / p["focal"] - 1 / p["object"]
    if abs(denominator) < 1e-12:
        raise ValueError("Object at the focal plane: the image is at infinity.")
    di=1/denominator
    mag=-di/p["object"]
    x=np.array([0, p["object"], p["object"], p["object"]+di]); y=np.array([0,0,p["height"],p["height"]*mag])
    return SimulationResult(np.array([p["object"],di,mag]),np.array([p["object"],di,mag]),
      "Grandeur","Valeur","Lentilles minces",
      {"Objet (m)":np.array([p["object"]]),"Image (m)":np.array([di]),"Grandissement":np.array([mag])},
      "1/f = 1/do + 1/di  |  γ = -di/do")

EXPERIMENT=Experiment("lenses","Lentilles minces","Thin lenses","◉",
 "Calculer la position et le grandissement d'une image.",
 "Calculate image position and magnification.",
 [Parameter("focal","Distance focale f","Focal length",0.1,-10,10,0.01,"%.3f"),
  Parameter("object","Distance objet do","Object distance",0.3,0.001,100,0.01,"%.3f"),
  Parameter("height","Hauteur objet","Object height",0.1,0.001,10,0.01,"%.3f")],simulate)
