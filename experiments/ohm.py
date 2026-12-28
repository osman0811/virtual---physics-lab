import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    i=np.linspace(0,p["imax"],700); v=p["R"]*i
    return SimulationResult(i,v,"Courant (A)","Tension (V)","Loi d'Ohm",
      {"Puissance (W)":v*i},"V = R I")

EXPERIMENT=Experiment("ohm","Loi d'Ohm","Ohm's law","Ω",
 "Tracer la tension en fonction du courant.",
 "Plot voltage versus current.",
 [Parameter("R","Résistance R","Resistance",10,0.01,1e6,1),
  Parameter("imax","Courant maximal","Maximum current",2,0.01,100,0.01)],simulate)
