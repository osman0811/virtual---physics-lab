import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],1000); y=np.zeros_like(t)
    for n in range(1,p["harmonics"]+1):
        y+=(1/n)*np.sin(2*np.pi*n*p["fundamental"]*t)
    return SimulationResult(t,y,"Temps (s)","Amplitude","Série de Fourier",
      {"Fréquence fondamentale (Hz)":np.full_like(t,p["fundamental"])},
      "f(t)=Σ sin(nω₀t)/n")

EXPERIMENT=Experiment("fourier","Série de Fourier","Fourier series","Σ",
 "Construire une onde à partir de ses harmoniques.",
 "Build a wave from its harmonics.",
 [Parameter("fundamental","Fréquence fondamentale","Fundamental frequency",1,0.01,100,0.1),
  Parameter("harmonics","Nombre d'harmoniques","Number of harmonics",5,1,30,1),
  Parameter("duration","Durée","Duration",3,0.1,100,0.1)],simulate)
