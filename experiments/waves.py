import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    x=np.linspace(0,p["length"],800); t=np.linspace(0,p["duration"],500)
    xx,tt=np.meshgrid(x,t)
    y=p["amplitude"]*np.sin(p["k"]*xx-p["omega"]*tt)
    return SimulationResult(x,y[0],"Position x (m)","Déplacement y (m)","Ondes mécaniques",
      {"Vitesse (m/s)":np.full_like(x,p["omega"]/p["k"])},
      "y(x,t)=A sin(kx-ωt)")

EXPERIMENT=Experiment("waves","Ondes mécaniques","Mechanical waves","≋",
 "Visualiser une onde progressive sinusoïdale.",
 "Visualize a sinusoidal traveling wave.",
 [Parameter("amplitude","Amplitude A","Amplitude",1,-10,10,0.1),Parameter("k","Nombre d'onde k","Wave number",2,0.01,100,0.01),
  Parameter("omega","Pulsation ω","Angular frequency",4,0.01,100,0.01),Parameter("length","Longueur du domaine","Domain length",10,0.1,100,0.1),
  Parameter("duration","Durée","Duration",5,0.1,100,0.1)],simulate)
