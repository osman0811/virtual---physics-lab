import numpy as np

from .base import Experiment, Parameter, SimulationResult


GAS_CONSTANT = 8.314462618


def simulate(p):
    if p["volume_min"] >= p["volume_max"]:
        raise ValueError("Maximum volume must be greater than minimum volume.")
    volume = np.linspace(p["volume_min"], p["volume_max"], 700)
    pressure = p["moles"] * GAS_CONSTANT * p["temperature"] / volume
    return SimulationResult(
        volume, pressure, "Volume V (m³)", "Pression P (Pa)",
        "Gaz parfait en transformation isotherme",
        {"Produit PV (J)": pressure * volume},
        "PV = nRT  (T constant)",
    )


EXPERIMENT = Experiment(
    "ideal_gas", "Gaz parfait (isotherme)", "Ideal gas (isothermal)", "♨",
    "Étudier la relation pression-volume d'un gaz parfait à température constante.",
    "Study the pressure-volume relation of an ideal gas at constant temperature.",
    [
        Parameter("moles", "Quantité n (mol)", "Amount n (mol)", 1, 0.001, 100, 0.1),
        Parameter("temperature", "Température T (K)", "Temperature T (K)", 300, 1, 2000, 1),
        Parameter("volume_min", "Volume minimal (m³)", "Minimum volume (m³)", 0.1, 0.001, 100, 0.01),
        Parameter("volume_max", "Volume maximal (m³)", "Maximum volume (m³)", 2, 0.01, 200, 0.1),
    ],
    simulate, "Thermodynamique", "Thermodynamics",
)
