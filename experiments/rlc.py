import numpy as np
from scipy.integrate import solve_ivp
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    t=np.linspace(0,p["duration"],800)
    def rhs(tt,z):
        q,i=z
        return [i,(p["voltage"]-p["R"]*i-q/p["C"])/p["L"]]
    sol=solve_ivp(rhs,(0,p["duration"]),[p["q0"],p["i0"]],t_eval=t)
    q,i=sol.y
    v=q/p["C"]
    return SimulationResult(t,v,"Temps (s)","Tension (V)","Circuit RLC",
      {"Courant (A)":i,"Charge (C)":q},
      "L I' + R I + Q/C = V")

EXPERIMENT=Experiment("rlc","Circuit RLC","RLC circuit","RLC",
 "Simuler les oscillations libres d'un circuit RLC série.",
 "Simulate free oscillations in a series RLC circuit.",
 [Parameter("R","Résistance R","Resistance",10,0,1000,0.1),Parameter("L","Inductance L","Inductance",0.1,1e-6,100,0.01,"%.4f"),
  Parameter("C","Capacité C","Capacitance",0.001,1e-9,10,0.0001,"%.6f"),Parameter("voltage","Tension","Voltage",5,-100,100,0.1),
  Parameter("q0","Charge initiale","Initial charge",0,-1,1,0.01),Parameter("i0","Courant initial","Initial current",0,-10,10,0.01),
  Parameter("duration","Durée","Duration",0.5,0.01,100,0.01)],simulate)
