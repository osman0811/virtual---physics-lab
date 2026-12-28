import numpy as np
from scipy.integrate import solve_ivp
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],700)
    def rhs(tt,z): return [z[1],(p["force"]*np.cos(p["omega"]*tt)-p["c"]*z[1]-p["k"]*z[0])/p["mass"]]
    sol=solve_ivp(rhs,(0,p["duration"]),[p["x0"],p["v0"]],t_eval=t)
    x,v=sol.y
    return SimulationResult(t,x,"Temps (s)","Position (m)","Oscillations forcées",
      {"Vitesse (m/s)":v,"Force (N)":p["force"]*np.cos(p["omega"]*t)},
      "m x'' + c x' + k x = F0 cos(ωt)")

EXPERIMENT=Experiment("forced","Oscillations forcées","Forced oscillations","↗",
 "Appliquer une force périodique à un système masse-ressort.",
 "Apply a periodic force to a mass-spring system.",
 [Parameter("mass","Masse","Mass",1,0.01,100,0.01),Parameter("k","Constante k","Spring constant",10,0.01,1000,0.1),
  Parameter("c","Amortissement c","Damping coefficient",0.5,0,100,0.01),Parameter("force","Amplitude F₀","Force amplitude",1,0,100,0.1),
  Parameter("omega","Fréquence angulaire ω","Angular frequency",2,0.01,100,0.01),Parameter("x0","Position initiale","Initial position",0,-10,10,0.01),
  Parameter("v0","Vitesse initiale","Initial velocity",0,-100,100,0.1),Parameter("duration","Durée","Duration",30,0.1,120,0.1)],simulate)
