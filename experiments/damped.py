import numpy as np
from scipy.integrate import solve_ivp
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],700)
    def rhs(tt,z): return [z[1],-(p["c"]/p["mass"])*z[1]-(p["k"]/p["mass"])*z[0]]
    sol=solve_ivp(rhs,(0,p["duration"]),[p["x0"],p["v0"]],t_eval=t)
    x,v=sol.y
    return SimulationResult(t,x,"Temps (s)","Position (m)","Oscillations amorties",
      {"Vitesse (m/s)":v,"Énergie (J)":0.5*p["k"]*x*x+0.5*p["mass"]*v*v},
      "m x'' + c x' + k x = 0")

EXPERIMENT=Experiment("damped","Oscillations amorties","Damped oscillations","∿",
 "Observer les effets du frottement sur une oscillation.",
 "Observe damping effects on oscillation.",
 [Parameter("mass","Masse","Mass",1,0.01,100,0.01),Parameter("k","Constante k","Spring constant",10,0.01,1000,0.1),
  Parameter("c","Coefficient c","Damping coefficient",0.5,0,100,0.01),Parameter("x0","Position initiale","Initial position",0.2,-10,10,0.01),
  Parameter("v0","Vitesse initiale","Initial velocity",0,-100,100,0.1),Parameter("duration","Durée","Duration",15,0.1,120,0.1)],simulate)
