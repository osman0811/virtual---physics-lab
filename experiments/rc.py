import numpy as np
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    tau=p["R"]*p["C"]; duration=p["duration"]; t=np.linspace(0,duration,700)
    v=p["voltage"]*(1-np.exp(-t/tau)); i=p["voltage"]/p["R"]*np.exp(-t/tau)
    return SimulationResult(t,v,"Temps (s)","Tension UC (V)","Circuit RC",
      {"Courant (A)":i,"Tension source (V)":np.full_like(t,p["voltage"])},
      "UC(t)=V(1-e⁻ᵗ/RC)")

EXPERIMENT=Experiment("rc","Circuit RC","RC circuit","RC",
 "Étudier la charge d'un condensateur dans un circuit RC.",
 "Study capacitor charging in an RC circuit.",
 [Parameter("R","Résistance R","Resistance",1000,0.01,1e7,10,"%.2f"),
  Parameter("C","Capacité C","Capacitance",0.001,1e-9,10,0.0001,"%.6f"),
  Parameter("voltage","Tension V","Voltage",5,-100,100,0.1),
  Parameter("duration","Durée","Duration",5,0.01,100,0.1)],simulate)
