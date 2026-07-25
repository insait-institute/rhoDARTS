from torch import complex64 as CTYPE
from torch import float32 as RTYPE

from .config import QTORCH_CONFIG,updateConfig

from .quantumstate import Statevector,DensityMatrix,fidelity
from .unitaries import (STANDARD_GATES_DICT,copyStandardGatesTo,PAULIS,
                        getFullMatrix,getPauliStringMatrix)

__all__ = [
    'CTYPE','RYPE',
    'QTORCH_CONFIG','updateConfig',
    'Statevector', 'DensityMatrix','fidelity',
    'STANDARD_GATES_DICT','copyStandardGatesTo','PAULIS',
    'getFullMatrix','getPauliStringMatrix','applyGate'
]