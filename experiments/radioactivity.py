import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],700)
    n=p["n0"]*np.exp(-p["lambda"]*t)
    activity=p["lambda"]*n
    return SimulationResult(t,n,"Temps (s)","Nombre de noyaux","Radioactivité",
      {"Activité":activity,"Demi-vie (s)":np.full_like(t,np.log(2)/p["lambda"])},
      "N(t)=N0 e⁻λt")

EXPERIMENT=Experiment("radioactivity","Radioactivité","Radioactivity","☢",
 "Étudier la décroissance radioactive et la demi-vie.",
 "Study radioactive decay and half-life.",
 [Parameter("n0","Nombre initial N₀","Initial nuclei",1000,0.01,1e9,100,"%.0f"),
  Parameter("lambda","Constante λ","Decay constant",0.1,1e-6,10,0.01),
  Parameter("duration","Durée","Duration",30,0.1,1000,1)],simulate)
