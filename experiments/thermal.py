import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    x=np.linspace(0,p["length"],700)
    y=p["left"]+(p["right"]-p["left"])*x/p["length"]
    if p["diffusion"]>0:
        y=p["left"]+(p["right"]-p["left"])*(1-np.exp(-p["diffusion"]*x))/(-np.expm1(-p["diffusion"]*p["length"]))
    return SimulationResult(x,y,"Position x (m)","Température (°C)","Diffusion thermique",
      {"Gradient (°C/m)":np.gradient(y,x)},"d²T/dx² = 0")

EXPERIMENT=Experiment("thermal","Diffusion thermique","Thermal diffusion","♨",
 "Étudier un profil thermique stationnaire simplifié.",
 "Study a simplified steady-state temperature profile.",
 [Parameter("length","Longueur","Length",1,0.01,100,0.1),Parameter("left","Température gauche","Left temperature",100,-273,1000,1),
  Parameter("right","Température droite","Right temperature",20,-273,1000,1),
  Parameter("diffusion","Coefficient de diffusion","Diffusion coefficient",0,0,10,0.01)],simulate)
