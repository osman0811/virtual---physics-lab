import numpy as np
from scipy.integrate import solve_ivp
from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    t=np.linspace(0,p["duration"],700)
    omega=np.sqrt(p["k"]/p["mass"])
    def rhs(tt,z): return [z[1],-(p["k"]/p["mass"])*z[0]]
    sol=solve_ivp(rhs,(0,p["duration"]),[p["x0"],p["v0"]],t_eval=t)
    x,v=sol.y
    energy=0.5*p["k"]*x*x+0.5*p["mass"]*v*v
    return SimulationResult(t,x,"Temps (s)","Position (m)","Oscillateur harmonique",
      {"Vitesse (m/s)":v,"Accélération (m/s²)":-(p["k"]/p["mass"])*x,"Énergie (J)":energy},
      "m x'' + k x = 0")


EXPERIMENT=Experiment("harmonic","Oscillateur harmonique","Harmonic oscillator","〰",
 "Étudier un système masse-ressort sans amortissement.",
 "Study an undamped mass-spring system.",
 [Parameter("mass","Masse","Mass",1,0.01,100,0.01),
  Parameter("k","Constante du ressort k","Spring constant",10,0.01,1000,0.1),
  Parameter("x0","Position initiale","Initial position",0.2,-10,10,0.01),
  Parameter("v0","Vitesse initiale","Initial velocity",0,-100,100,0.1),
  Parameter("duration","Durée","Duration",15,0.1,120,0.1)],simulate)
