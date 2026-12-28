import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    di=1/(1/p["focal"]-1/p["object"])
    mag=-di/p["object"]
    x=np.array([p["object"],di,mag])
    return SimulationResult(x,x,"Grandeur","Valeur","Miroirs",
      {"Distance objet":np.array([p["object"]]),"Distance image":np.array([di]),"Grandissement":np.array([mag])},
      "1/f = 1/do + 1/di")

EXPERIMENT=Experiment("mirrors","Miroirs","Mirrors","◑",
 "Calculer l'image formée par un miroir sphérique.",
 "Calculate an image formed by a spherical mirror.",
 [Parameter("focal","Distance focale f","Focal length",0.2,-10,10,0.01,"%.3f"),
  Parameter("object","Distance objet do","Object distance",0.5,0.001,100,0.01,"%.3f")],simulate)
