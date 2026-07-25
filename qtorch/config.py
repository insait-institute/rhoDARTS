from typing import Literal,Any
from warnings import warn

_config_keys = Literal[
    'skipValidation',
    'SKIP_IDENTITY_PRODUCTS',
    'BUILD_FULL_MATRIX',
]

QTORCH_CONFIG:dict[_config_keys,Any] = {
    'skipValidation': False,
    'SKIP_IDENTITY_PRODUCTS': False,
    'BUILD_FULL_MATRIX': False,
}


def updateConfig(key:_config_keys, value)->None:
    global QTORCH_CONFIG
    QTORCH_CONFIG[key] = value
