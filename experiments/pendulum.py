import numpy as np
from scipy.integrate import solve_ivp
from .base import Experiment, Parameter, SimulationResult


def simulate(p):
    t = np.linspace(0,p["duration"],700)
    def rhs(tt,z):
        return [z[1], -(p["g"]/p["length"])*np.sin(z[0])]
    sol=solve_ivp(rhs,(0,p["duration"]),[np.deg2rad(p["angle"]),p["omega"]],t_eval=t)
    if not sol.success: raise RuntimeError(sol.message)
    theta=sol.y[0]; omega=sol.y[1]
    return SimulationResult(t,theta,"Temps (s)","Angle (rad)","Pendule simple",
      {"Vitesse angulaire (rad/s)":omega,
       "Énergie (J)": p["mass"]*p["g"]*p["length"]*(1-np.cos(theta))+0.5*p["mass"]*(p["length"]*omega)**2},
      "θ'' + (g/L) sin(θ) = 0")


EXPERIMENT=Experiment("pendulum","Pendule simple","Simple pendulum","◉",
 "Résoudre le mouvement non linéaire d'un pendule.",
 "Solve the nonlinear motion of a pendulum.",
 [Parameter("length","Longueur L","Length",1,0.01,20,0.01),
  Parameter("mass","Masse","Mass",1,0.01,100,0.01),
  Parameter("angle","Angle initial","Initial angle",20,-90,90,1),
  Parameter("omega","Vitesse angulaire initiale","Initial angular velocity",0,-10,10,0.01),
  Parameter("g","Accélération g","Gravity",9.81,0.01,30,0.01),
  Parameter("duration","Durée","Duration",10,0.1,120,0.1)],simulate)
