import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    omega0=np.sqrt(p["k"]/p["mass"])
    w=np.linspace(0.1*omega0,2.5*omega0,700)
    denom=(p["k"]-p["mass"]*w*w)**2+(p["c"]*w)**2
    amplitude=p["force"]/np.sqrt(denom)
    phase=np.arctan2(p["c"]*w,p["k"]-p["mass"]*w*w)
    return SimulationResult(w,amplitude,"Pulsation ω (rad/s)","Amplitude (m)","Résonance",
      {"Phase (rad)":phase,"ω₀ (rad/s)":np.full_like(w,omega0)},
      "A(ω) = F0 / sqrt((k-mω²)²+(cω)²)")

EXPERIMENT=Experiment("resonance","Résonance","Resonance","≋",
 "Tracer la courbe d'amplitude en fonction de la fréquence.",
 "Plot amplitude versus driving frequency.",
 [Parameter("mass","Masse","Mass",1,0.01,100,0.01),Parameter("k","Constante k","Spring constant",10,0.01,1000,0.1),
  Parameter("c","Amortissement c","Damping coefficient",0.5,0,100,0.01),Parameter("force","Amplitude F₀","Force amplitude",1,0,100,0.1)],simulate)
