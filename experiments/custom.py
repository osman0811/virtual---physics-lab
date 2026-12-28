import numpy as np
from utils.safe_expression import evaluate_expression
from .base import Experiment, Parameter, SimulationResult

def simulate(p):
    x=np.linspace(p["xmin"],p["xmax"],800)
    y=evaluate_expression(p["formula"],x)
    y=np.asarray(y,dtype=float)
    if y.ndim==0: y=np.full_like(x,float(y))
    y=np.broadcast_to(y,x.shape)
    if not np.all(np.isfinite(y)): raise ValueError("La formule produit des valeurs non finies.")
    return SimulationResult(x,y,"x","y(x)",f"Expérience personnalisée: y = {p['formula']}",
      {"Dérivée (approximative)":np.gradient(y,x)},
      f"y = {p['formula']}")

EXPERIMENT=Experiment("custom","Expérience personnalisée","Custom experiment","✎",
 "Entrer une fonction mathématique sûre à évaluer.",
 "Enter a safe custom mathematical function.",
 [Parameter("xmin","Borne minimale","Minimum bound",-10,-1e6,1e6,0.1),
  Parameter("xmax","Borne maximale","Maximum bound",10,-1e6,1e6,0.1)],simulate)
