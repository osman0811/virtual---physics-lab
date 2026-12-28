import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(p["tmin"],p["tmax"],700)
    y=p["y0"]*np.exp(p["rate"]*t)
    return SimulationResult(t,y,"Temps","Valeur","Croissance et décroissance exponentielle",
      {"Dérivée":p["rate"]*y},"y(t)=y0 eᵏᵗ")

EXPERIMENT=Experiment("exponential","Croissance/décroissance exponentielle","Exponential growth/decay","eˣ",
 "Comparer les modes de croissance et décroissance.",
 "Compare growth and decay modes.",
 [Parameter("y0","Valeur initiale y₀","Initial value",1,-1e6,1e6,0.1),Parameter("rate","Taux k","Rate",-0.2,-10,10,0.01),
  Parameter("tmin","Temps initial","Initial time",0,-100,100,0.1),Parameter("tmax","Temps final","Final time",30,-100,100,0.1)],simulate)
