# alphanet/__init__.py

from .layers import (
    QuantumLayer, 
    BitLinear158, 
    RMSNorm, 
    SpikingLIF, 
    MultiHeadAttention
)

from .model import QBitSNN

# Ahora solo exportamos UCF101DALILoader
from .data import UCF101DALILoader

from .train import create_train_state, train_epoch, train_step