import jax
import jax.numpy as jnp
from flax import linen as nn
from .layers import WaveTernaryQuantumLayer, BitLinear158, SpikingGIF, RMSNorm, TemporalAttention

class QBitSNN(nn.Module):
    hidden_dim: int
    output_dim: int
    time_steps: int = 32

    def setup(self):
        """
        Definimos toda la estructura y parámetros AQUÍ.
        """
        input_feats = 12288 
        self.pre_norm = RMSNorm(dim=input_feats, name='PreNorm')
    
        # Sincronizamos: Proyectamos la entrada directamente al espacio oculto
        self.quantum = WaveTernaryQuantumLayer(output_dim=self.hidden_dim, name='QuantumWaveCore')

        self.bitnet = BitLinear158(features=self.hidden_dim, name='BitNetCore')
        self.gif = SpikingGIF(name='SpikingNeuron')
        self.temp_attn = TemporalAttention(name='TempAttn')
        self.readout = nn.Dense(self.output_dim, name='Readout')
        self.quantum_gain = self.param('quantum_gain', nn.initializers.ones, ())

    def __call__(self, x):
        batch_size = x.shape[0]

        # Estado inicial (Carry) para el motor SNN
        init_carry = (jnp.zeros((batch_size, self.hidden_dim)), 
                      jnp.zeros((batch_size, self.hidden_dim)))

        # Definimos la función de paso temporal
        def step_fn(model, carry, xt):
            # Normalización -> Onda Cuántica Ternaria
            xt_norm = model.pre_norm(xt)
            q_ternary = model.quantum(xt_norm) 
            
            # Aplicar la ganancia aprendible (usando el atributo de setup)
            q_scaled = q_ternary * model.quantum_gain
            
            # Proyección BitNet -> Neurona GIF
            current = model.bitnet(q_scaled)
            spike, next_carry = model.gif(current, carry)
            
            return next_carry, spike

        # Motor de escaneo temporal optimizado
        scanned_fn = nn.scan(
            step_fn, 
            variable_broadcast='params',
            split_rngs={'params': False}, 
            in_axes=0, 
            out_axes=0
        )

        # Reordenar: (Batch, Time, Feats) -> (Time, Batch, Feats)
        x_time_first = jnp.transpose(x, (1, 0, 2))
        
        # Ejecución del bucle en GPU
        _, spike_history = scanned_fn(self, init_carry, x_time_first)
        
        # Reordenar salida: (Time, Batch, Hidden) -> (Batch, Time, Hidden)
        spikes = jnp.transpose(spike_history, (1, 0, 2))

        # 3. Readout con Atención Temporal
        weighted_activity = self.temp_attn(spikes)
        logits = self.readout(weighted_activity)
        
        return logits, spikes