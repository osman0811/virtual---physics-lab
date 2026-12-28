import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    x=np.linspace(p["xmin"],p["xmax"],700); f=p["k"]*x
    return SimulationResult(x,f,"Déformation x (m)","Force (N)","Loi de Hooke",
      {"Énergie potentielle (J)":0.5*p["k"]*x*x},"F = -kx")

EXPERIMENT=Experiment("hooke","Loi de Hooke","Hooke's law","↔",
 "Tracer la force exercée par un ressort.",
 "Plot the force exerted by a spring.",
 [Parameter("k","Constante k","Spring constant",10,0.01,1000,0.1),Parameter("xmin","Déformation minimale","Minimum deformation",-0.5,-10,0,0.01),
  Parameter("xmax","Déformation maximale","Maximum deformation",0.5,0,10,0.01)],simulate)
