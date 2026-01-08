import jax
import jax.numpy as jnp
from flax import linen as nn
# Importamos SpikingGIF en lugar de SpikingLIF
from .layers import QuantumLayer, BitLinear158, SpikingGIF, RMSNorm

class QBitSNN(nn.Module):
    hidden_dim: int
    output_dim: int
    time_steps: int = 10
    
    @nn.compact
    def __call__(self, x):
        """
        x shape: (Batch, Time, InputFeatures)
        """
        batch_size = x.shape[0]
        
        # --- 1. INICIALIZACIÓN DE ESTADOS ---
        # El modelo GIF requiere rastrear el voltaje y la fatiga (adaptación)
        voltage_state = jnp.zeros((batch_size, self.hidden_dim))
        adaptation_state = jnp.zeros((batch_size, self.hidden_dim))
        
        # --- 2. DEFINICIÓN DE CAPAS ---
        quantum = QuantumLayer(num_qubits=x.shape[-1], name='QuantumCore')
        
        # Estabilizador para BitNet
        pre_norm = RMSNorm(dim=x.shape[-1], name='PreNorm')
        
        # Proyección Ternaria (-1, 0, 1)
        bitnet = BitLinear158(features=self.hidden_dim, name='BitNetCore')
        
        # Neurona con Adaptación Generalizada
        gif = SpikingGIF(name='SpikingNeuron')
        
        # Capa de salida (Clasificación)
        readout = nn.Dense(self.output_dim, name='Readout')
        
        spike_history = []
        
        # --- 3. BUCLE TEMPORAL (SNN DYNAMICS) ---
        for t in range(self.time_steps):
            # Selección del frame actual
            if x.ndim == 3:
                xt = x[:, t, :]
            else:
                xt = x
            
            # A. Codificación Cuántica
            q_out = quantum(xt)
            
            # B. Procesamiento BitNet (Normalizar -> Proyectar)
            q_norm = pre_norm(q_out) 
            current = bitnet(q_norm)
            
            # C. Dinámica GIF
            # Ahora pasamos y recibimos 2 estados: voltage y adaptation
            spike, voltage_state, adaptation_state = gif(current, voltage_state, adaptation_state)
            spike_history.append(spike)
            
        # --- 4. SALIDA Y CLASIFICACIÓN ---
        # Stack spikes: (Batch, Time, Hidden)
        spikes = jnp.stack(spike_history, axis=1)
        
        # Calculamos la tasa de disparo promedio (Firing Rate)
        firing_rate = jnp.mean(spikes, axis=1)
        
        # Predicción final basada en la actividad de las neuronas
        logits = readout(firing_rate)
        
        return logits, spikes