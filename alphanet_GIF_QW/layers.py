import jax
import jax.numpy as jnp
from flax import linen as nn
from jax import custom_vjp

# --- 1. UTILITIES & NORMS ---
class RMSNorm(nn.Module):
    dim: int
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)
        x_norm = x / rms
        scale = self.param('scale', nn.initializers.ones, (self.dim,))
        return x_norm * scale

# --- 2. SURROGATE GRADIENT ---
@custom_vjp
def spike_fn(x):
    return (x > 0.0).astype(jnp.float32)

def spike_fn_fwd(x):
    return spike_fn(x), x

def spike_fn_bwd(res, g):
    x = res
    beta = 10.0
    grad_x = g / (1 + jnp.abs(beta * x))**2
    return (grad_x,)

spike_fn.defvjp(spike_fn_fwd, spike_fn_bwd)

# --- 3. QUANTUM LAYER ---
class WaveTernaryQuantumLayer(nn.Module):
    output_dim: int # Cambiamos para controlar el tamaño de salida
    
    @nn.compact
    def __call__(self, x):
        # REDUCCIÓN: De 12288 a 512. Esto salva tu VRAM y RAM.
        projected = nn.Dense(self.output_dim, 
                             kernel_init=nn.initializers.normal(0.02), 
                             name="WaveProjector")(x)
        
        # Ahora theta, freq y threshold son de tamaño 512
        theta = self.param('theta', nn.initializers.normal(stddev=1.0), (self.output_dim,))
        freq = self.param('freq', nn.initializers.normal(stddev=1.0), (self.output_dim,))
        
        wave = jnp.sin(freq * projected + theta)
        
        threshold = self.param('threshold', nn.initializers.constant(0.5), (self.output_dim,))
        abs_threshold = jnp.abs(threshold) + 0.05
        
        ternary = jnp.where(wave > abs_threshold, 1.0,
                  jnp.where(wave < -abs_threshold, -1.0, 0.0))
        
        return wave + jax.lax.stop_gradient(ternary - wave)

# --- 4. BITNET b1.58 LAYER ---
def activation_quant(x):
    scale = 127.0 / jnp.max(jnp.abs(x), axis=-1, keepdims=True).clip(min=1e-5)
    y = jnp.round(x * scale)
    y = jnp.clip(y, -128, 127)
    return y / scale

def weight_quant(w):
    scale = jnp.mean(jnp.abs(w))
    w_scaled = w / scale.clip(min=1e-5)
    w_quant = jnp.round(jnp.clip(w_scaled, -1.0, 1.0))
    return w_quant, scale

class BitLinear158(nn.Module):
    features: int
    use_bias: bool = False
    
    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]
        w = self.param('kernel', nn.initializers.lecun_normal(), (in_features, self.features))
        
        w_quant, w_scale = weight_quant(w)
        w_ste = w + jax.lax.stop_gradient(w_quant * w_scale - w)
        
        x_quant = activation_quant(x)
        x_ste = x + jax.lax.stop_gradient(x_quant - x)
        
        out = jnp.dot(x_ste, w_ste)
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            out = out + bias
        return out

# --- 5. SPIKING LAYER (GIF optimizada para Scan) ---
class SpikingGIF(nn.Module):
    """
    Generalized Integrate-and-Fire optimizada para jax.lax.scan.
    """
    tau_m: float = 0.95    # Retiene más energía (antes 0.9)
    tau_w: float = 0.75    # La fatiga desaparece más rápido (antes 0.8)
    a: float = 0.005       # Menos acoplamiento de fatiga (antes 0.01)
    b: float = 0.3         # El spike cansa menos a la neurona (antes 0.5)
    threshold: float = 0.7 # Más fácil de disparar (antes 1.0)
    @nn.compact
    def __call__(self, x, state):
        """
        x: entrada (corriente)
        state: tupla (voltaje, adaptación) -> (v, w)
        """
        v, w = state
        
        # 1. Dinámica de adaptación
        new_w = w * self.tau_w + self.a * v
        
        # 2. Dinámica de voltaje (frenada por w)
        new_voltage = v * self.tau_m + x - new_w
        
        # 3. Spike con gradiente subrogado
        spike = spike_fn(new_voltage - self.threshold)
        
        # 4. Reset y actualización de fatiga
        final_voltage = new_voltage - (self.threshold * spike)
        final_w = new_w + (self.b * spike)
        
        return spike, (final_voltage, final_w)

# --- 6. TEMPORAL ATTENTION READOUT ---
class TemporalAttention(nn.Module):
    """
    Implementación del punto 3: Aprende qué frames son más importantes 
    en lugar de promediarlos todos por igual.
    """
    @nn.compact
    def __call__(self, spikes):
        # spikes shape: (Batch, Time, Hidden)
        # 1. Generar pesos de atención por frame
        # Colapsamos la dimensión hidden para tener un score por paso de tiempo
        attn_weights = nn.Dense(1)(spikes) # (Batch, Time, 1)
        attn_weights = jax.nn.softmax(attn_weights, axis=1)
        
        # 2. Aplicar pesos a los spikes
        weighted_spikes = spikes * attn_weights
        
        # 3. Sumar para obtener el vector de "firing rate" ponderado
        return jnp.sum(weighted_spikes, axis=1)

# --- 7. EFFICIENT ATTENTION (BitNet Projections) ---
class MultiHeadAttention(nn.Module):
    num_heads: int = 8
    head_dim: int = 64
    
    @nn.compact
    def __call__(self, x):
        batch_size, seq_len, features = x.shape
        qkv_dim = self.num_heads * self.head_dim
        
        # Proyecciones usando BitNet para ahorrar VRAM
        query = BitLinear158(qkv_dim, name='query')(x)
        key = BitLinear158(qkv_dim, name='key')(x)
        value = BitLinear158(qkv_dim, name='value')(x)
        
        # Reorganizar cabezas
        def split_heads(tensor):
            return tensor.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k, v = split_heads(query), split_heads(key), split_heads(value)
        
        # Scaled Dot-Product Attention
        dots = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(self.head_dim)
        
        # Máscara causal (opcional, útil para video pero vital en texto)
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        dots = jnp.where(mask == 0, -1e9, dots)
        
        attn = jax.nn.softmax(dots, axis=-1)
        out = jnp.matmul(attn, v).transpose(0, 2, 1, 3).reshape(batch_size, seq_len, qkv_dim)
        
        return BitLinear158(features, name='output')(out)