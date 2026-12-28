from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Optional

import numpy as np


@dataclass
class Parameter:
    key: str
    label_fr: str
    label_en: str
    default: float
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: float = 0.01
    format: str = "%.4f"


@dataclass
class SimulationResult:
    x: np.ndarray
    y: np.ndarray
    x_label: str
    y_label: str
    title: str
    series: Dict[str, np.ndarray] = field(default_factory=dict)
    equation: str = ""
    notes: str = ""


@dataclass
class Experiment:
    key: str
    name_fr: str
    name_en: str
    icon: str
    description_fr: str
    description_en: str
    parameters: Iterable[Parameter]
    simulate: Callable[[Dict[str, float]], SimulationResult]
    category_fr: str = "Physique"
    category_en: str = "Physics"
