import jax
import jax.numpy as jnp
from flax import linen as nn
from .layers import QuantumLayer, BitLinear158, SpikingGIF, RMSNorm, TemporalAttention

class QBitSNN(nn.Module):
    hidden_dim: int
    output_dim: int
    time_steps: int = 32
    
    @nn.compact
    def __call__(self, x):
        batch_size = x.shape[0]
        
        # 1. DEFINICIÓN DE CAPAS (FUERA DEL STEP_FN)
        # Al definirlas aquí, Flax las inicializa correctamente antes del scan
        quantum = QuantumLayer(num_qubits=x.shape[-1], name='QuantumCore')
        pre_norm = RMSNorm(dim=x.shape[-1], name='PreNorm')
        bitnet = BitLinear158(features=self.hidden_dim, name='BitNetCore')
        gif = SpikingGIF(name='SpikingNeuron')
        
        # 2. MOTOR DE ESCANEO
        init_carry = (
            jnp.zeros((batch_size, self.hidden_dim)), # v
            jnp.zeros((batch_size, self.hidden_dim))  # w
        )

        # Usamos nn.scan para que Flax maneje los parámetros correctamente
        # Esto envuelve jax.lax.scan pero es compatible con self.param
        def step_fn(model, carry, xt):
            q_out = quantum(xt)
            q_norm = pre_norm(q_out) 
            current = bitnet(q_norm)
            spike, next_carry = gif(current, carry)
            return next_carry, spike

        # nn.scan es la versión de Flax que soluciona tu error
        scanned_fn = nn.scan(
            step_fn,
            variable_broadcast='params', # Compartir pesos en el tiempo
            split_rngs={'params': False},
            in_axes=0, 
            out_axes=0
        )

        # Reordenar x a (Time, Batch, Features)
        x_time_first = jnp.transpose(x, (1, 0, 2))
        
        # Ejecutar el scan
        final_state, spike_history = scanned_fn(self, init_carry, x_time_first)
        
        # Volver a (Batch, Time, Hidden)
        spikes = jnp.transpose(spike_history, (1, 0, 2))

        # 3. ATENCIÓN TEMPORAL Y READOUT
        weighted_activity = TemporalAttention(name='TempAttn')(spikes)
        logits = nn.Dense(self.output_dim, name='Readout')(weighted_activity)
        
        return logits, spikes