import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],700)
    x=p["radius"]*np.cos(p["omega"]*t+p["phase"])
    y=p["radius"]*np.sin(p["omega"]*t+p["phase"])
    acceleration=p["omega"]**2*p["radius"]
    return SimulationResult(t,x,"Temps (s)","Position x (m)","Mouvement circulaire",
      {"Position y (m)":y,"Accélération centripète (m/s²)":np.full_like(t,acceleration)},
      "x=r cos(ωt+φ)  |  y=r sin(ωt+φ)")

EXPERIMENT=Experiment("circular","Mouvement circulaire","Circular motion","◎",
 "Visualiser un mouvement circulaire uniforme.",
 "Visualize uniform circular motion.",
 [Parameter("radius","Rayon r","Radius",1,0.01,100,0.1),Parameter("omega","Vitesse angulaire ω","Angular velocity",1,-100,100,0.1),
  Parameter("phase","Phase φ","Phase",0,-6.28,6.28,0.01),Parameter("duration","Durée","Duration",10,0.1,120,0.1)],simulate)
