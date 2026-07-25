from typing import Literal

_config_keys = Literal[
    'USE_FULL_MATRICES',
]

QAS_CONFIG:dict[_config_keys,bool] = {
    'USE_FULL_MATRICES': False,
}

def update_QAS_config(key:_config_keys, value:bool)->None:
    global QAS_CONFIG
    QAS_CONFIG[key] = value