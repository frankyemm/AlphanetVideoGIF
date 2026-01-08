import jax
import jax.numpy as jnp
from flax import linen as nn
from jax import custom_vjp

# --- 1. UTILITIES & NORMS (Essential for BitNet Stability) ---

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.
    Crucial for BitNet stability to keep activations in check before quantization.
    """
    dim: int
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        # Calculate RMS
        rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)
        # Normalize
        x_norm = x / rms
        # Learnable scale parameter
        scale = self.param('scale', nn.initializers.ones, (self.dim,))
        return x_norm * scale

# --- 2. SURROGATE GRADIENT (For SNN) ---
# Mantenemos esto igual, es eficiente y necesario para tu parte spiking.
@custom_vjp
def spike_fn(x):
    return (x > 0.0).astype(jnp.float32)

def spike_fn_fwd(x):
    return spike_fn(x), x

def spike_fn_bwd(res, g):
    x = res
    beta = 10.0
    # Fast sigmoid derivative approximation
    grad_x = g / (1 + jnp.abs(beta * x))**2
    return (grad_x,)

spike_fn.defvjp(spike_fn_fwd, spike_fn_bwd)

# --- 3. QUANTUM LAYER ---
# Mantenemos la estructura.
class QuantumLayer(nn.Module):
    num_qubits: int
    
    @nn.compact
    def __call__(self, x):
        theta = self.param('theta', nn.initializers.normal(stddev=0.1), (self.num_qubits,))
        effective_theta = theta * x
        prob_one = jnp.sin(effective_theta / 2.0) ** 2
        return prob_one

# --- 4. BITNET b1.58 LAYER (The RAM Saver) ---

def activation_quant(x):
    """
    Quantizes activations to 8-bit range for efficient Matrix Multiply.
    Scale is calculated per-token (absmax).
    """
    scale = 127.0 / jnp.max(jnp.abs(x), axis=-1, keepdims=True).clip(min=1e-5)
    y = jnp.round(x * scale)
    y = jnp.clip(y, -128, 127)
    # Dequantize (STE pass-through logic for training stability)
    return y / scale

def weight_quant(w):
    """
    Quantizes weights to ternary {-1, 0, 1} using mean absolute scaling.
    This corresponds to BitNet b1.58 spec.
    """
    scale = jnp.mean(jnp.abs(w))
    # Scale weights
    w_scaled = w / scale.clip(min=1e-5)
    # Round to nearest integer (-1, 0, 1)
    w_quant = jnp.round(jnp.clip(w_scaled, -1.0, 1.0))
    # Return quantized weights + STE (Stop Gradient for backward pass)
    return w_quant, scale

class BitLinear158(nn.Module):
    features: int
    use_bias: bool = False
    
    @nn.compact
    def __call__(self, x):
        # 1. RMSNorm is often applied before BitLinear in complete blocks,
        # but having the option here or in the block is key. 
        # For raw BitLinear, we focus on the matmul.
        
        in_features = x.shape[-1]
        w = self.param('kernel', nn.initializers.lecun_normal(), (in_features, self.features))
        
        # 2. Quantize Weights (Ternary)
        w_quant, w_scale = weight_quant(w)
        
        # Apply Straight-Through Estimator (STE)
        # Forward: uses w_quant. Backward: updates w (float).
        w_ste = w + jax.lax.stop_gradient(w_quant * w_scale - w)
        
        # 3. Quantize Activations (8-bit) - CRITICAL for efficiency simulation
        # In a compiled C++/CUDA kernel, this allows INT8 additions instead of FP32 Mults.
        x_quant = activation_quant(x)
        x_ste = x + jax.lax.stop_gradient(x_quant - x)
        
        # 4. Efficient Operation (conceptually)
        # JAX will still do float math here unless we use specific low-level types,
        # but the mathematical landscape is now that of a 1.58-bit model.
        out = jnp.dot(x_ste, w_ste)
        
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            out = out + bias
            
        return out

# --- 5. SPIKING LAYER (De LIF a GIF) ---
class SpikingGIF(nn.Module):
    """
    Generalized Integrate-and-Fire (GIF).
    Añade una variable de adaptación 'w' que penaliza el disparo continuo.
    """
    tau_m: float = 0.9    # Decaimiento del voltaje (Leak)
    tau_w: float = 0.8    # Decaimiento de la adaptación (Memoria de fatiga)
    a: float = 0.01       # Acoplamiento sub-umbral (cuánto afecta el voltaje a la fatiga)
    b: float = 0.5        # Salto de adaptación (cuánta fatiga genera cada spike)
    threshold: float = 1.0

    @nn.compact
    def __call__(self, x, v, w):
        """
        x: entrada (corriente de BitNet)
        v: voltaje actual
        w: estado de adaptación actual
        """
        # 1. Dinámica de la adaptación (w)
        # La fatiga decae con el tiempo pero aumenta si el voltaje es alto
        new_w = w * self.tau_w + self.a * v
        
        # 2. Dinámica del Voltaje (v)
        # El voltaje decae y recibe la entrada, pero es frenado por la fatiga (w)
        new_voltage = v * self.tau_m + x - new_w
        
        # 3. Generación de Spike (usando tu spike_fn con gradiente subrogado)
        spike = spike_fn(new_voltage - self.threshold)
        
        # 4. Reset de Voltaje y Aumento de Fatiga
        # Si hay spike, el voltaje baja (soft reset) y la fatiga sube por 'b'
        final_voltage = new_voltage - (self.threshold * spike)
        final_w = new_w + (self.b * spike)
        
        return spike, final_voltage, final_w


# --- 6. EFFICIENT ATTENTION ---
class MultiHeadAttention(nn.Module):
    """
    Optimized Attention using BitLinear projections to save RAM/VRAM.
    """
    num_heads: int = 8
    head_dim: int = 64
    use_bitnet_proj: bool = True # Flag to switch efficiency
    
    @nn.compact
    def __call__(self, x):
        batch_size, seq_len, features = x.shape
        qkv_dim = self.num_heads * self.head_dim
        
        # --- OPTIMIZATION: Use BitLinear for Projections ---
        # This drastically reduces the parameter memory footprint.
        DenseClass = BitLinear158 if self.use_bitnet_proj else nn.Dense
        
        query = DenseClass(qkv_dim, name='query')(x)
        key = DenseClass(qkv_dim, name='key')(x)
        value = DenseClass(qkv_dim, name='value')(x)
        
        # Reshape
        query = query.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        key = key.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        value = value.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Transpose
        query = jnp.transpose(query, (0, 2, 1, 3))
        key = jnp.transpose(key, (0, 2, 1, 3))
        value = jnp.transpose(value, (0, 2, 1, 3))
        
        # Attention Scores
        # Note: We keep attention scores in float usually for stability, 
        # but FlashAttention (if available in JAX backend) would be better here.
        scores = jnp.matmul(query, jnp.transpose(key, (0, 1, 3, 2))) / jnp.sqrt(self.head_dim)
        
        # Causal mask
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        scores = jnp.where(mask[None, None, :, :] == 0, -1e9, scores)
        
        attn_weights = jax.nn.softmax(scores, axis=-1)
        
        attn_output = jnp.matmul(attn_weights, value)
        
        attn_output = jnp.transpose(attn_output, (0, 2, 1, 3))
        attn_output = attn_output.reshape(batch_size, seq_len, qkv_dim)
        
        # Final projection also quantized
        output = DenseClass(features, name='output')(attn_output)
        
        return output