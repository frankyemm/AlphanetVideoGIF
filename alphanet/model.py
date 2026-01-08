import jax
import jax.numpy as jnp
from flax import linen as nn
# Actualizamos los imports para usar la nueva capa optimizada y la norma
from .layers import QuantumLayer, BitLinear158, SpikingLIF, RMSNorm

class QBitSNN(nn.Module):
    hidden_dim: int
    output_dim: int
    time_steps: int = 10
    
    @nn.compact
    def __call__(self, x):
        # x shape: (Batch, Time, InputFeatures)
        batch_size = x.shape[0]
        
        # Initialize SNN State (Voltage)
        voltage_state = jnp.zeros((batch_size, self.hidden_dim))
        
        # --- DEFINICIÓN DE CAPAS ---
        quantum = QuantumLayer(num_qubits=x.shape[-1], name='QuantumCore')
        
        # 1. RMSNorm: Esencial antes de entrar a BitNet para estabilizar la cuantización
        #    Normalizamos la salida de la capa cuántica antes de proyectarla.
        pre_norm = RMSNorm(dim=x.shape[-1], name='PreNorm')
        
        # 2. BitLinear158: Reemplaza a BitDense para usar pesos {-1, 0, 1} y activaciones 8-bit
        bitnet = BitLinear158(features=self.hidden_dim, name='BitNetCore')
        
        lif = SpikingLIF(name='SpikingNeuron')
        readout = nn.Dense(self.output_dim, name='Readout')
        
        spike_history = []
        
        # Temporal Loop (SNN)
        for t in range(self.time_steps):
            if x.ndim == 3:
                xt = x[:, t, :]
            else:
                xt = x
            
            # A. Quantum Encoding
            q_out = quantum(xt)
            
            # B. BitNet Processing (con Normalización Previa)
            # Normalizamos -> Cuantizamos -> Multiplicamos
            q_norm = pre_norm(q_out) 
            current = bitnet(q_norm)
            
            # C. Spiking Neuron Dynamics
            spike, voltage_state = lif(current, voltage_state)
            spike_history.append(spike)
            
        # Stack spikes: (Batch, Time, Hidden)
        spikes = jnp.stack(spike_history, axis=1)
        
        # Readout: Average firing rate
        firing_rate = jnp.mean(spikes, axis=1)
        
        # Final prediction
        logits = readout(firing_rate)
        
        return logits, spikes