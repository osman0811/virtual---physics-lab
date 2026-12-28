from .free_fall import EXPERIMENT as free_fall
from .projectile import EXPERIMENT as projectile
from .pendulum import EXPERIMENT as pendulum
from .harmonic import EXPERIMENT as harmonic
from .damped import EXPERIMENT as damped
from .forced import EXPERIMENT as forced
from .resonance import EXPERIMENT as resonance
from .rc import EXPERIMENT as rc
from .rlc import EXPERIMENT as rlc
from .ohm import EXPERIMENT as ohm
from .circular import EXPERIMENT as circular
from .radioactivity import EXPERIMENT as radioactivity
from .exponential import EXPERIMENT as exponential
from .lenses import EXPERIMENT as lenses
from .mirrors import EXPERIMENT as mirrors
from .waves import EXPERIMENT as waves
from .fourier import EXPERIMENT as fourier
from .thermal import EXPERIMENT as thermal
from .hooke import EXPERIMENT as hooke
from .custom import EXPERIMENT as custom
from .atwood import EXPERIMENT as atwood
from .coupled_oscillators import EXPERIMENT as coupled_oscillators
from .interference import EXPERIMENT as interference
from .refraction import EXPERIMENT as refraction
from .coulomb import EXPERIMENT as coulomb
from .magnetic_particle import EXPERIMENT as magnetic_particle
from .ideal_gas import EXPERIMENT as ideal_gas


EXPERIMENTS = [
    free_fall, projectile, pendulum, harmonic, damped, forced, resonance,
    rc, rlc, ohm, circular, radioactivity, exponential, lenses, mirrors,
    waves, fourier, thermal, hooke, custom, atwood, coupled_oscillators,
    interference, refraction, coulomb, magnetic_particle, ideal_gas,
]

REGISTRY = {experiment.key: experiment for experiment in EXPERIMENTS}
