import jax
import jax.numpy as jnp
from flax.training import train_state
import optax
from .model import QBitSNN

class TrainState(train_state.TrainState):
    # Add a field to store the gradient mask
    grad_mask: any = None

def create_train_state(rng, model, input_shape, learning_rate=0.0003, total_steps=10000, accumulation_steps=4):
    """
    Initializes the training state with Memory Efficient Optimizer (Lion) 
    and Gradient Accumulation.
    """
    params = model.init(rng, jnp.ones(input_shape))['params']
    
    # 1. SCHEDULE: BitNet b1.58 often benefits from slightly different schedules, 
    # but we stick to cosine or exponential.
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate / 10,
        peak_value=learning_rate,
        warmup_steps=100,
        decay_steps=total_steps,
        end_value=learning_rate / 100
    )
    
    # 2. OPTIMIZER: LION (Evolved Sign Momentum)
    # Research shows Lion converges faster and uses ~50% less memory than AdamW.
    # Ideally suited for constrained RAM training.
    optimizer = optax.lion(learning_rate=schedule, weight_decay=0.01)
    
    # 3. GRADIENT ACCUMULATION (The RAM Saver)
    # effectively batch_size = physical_batch * accumulation_steps
    # This allows you to run tiny batches on RAM but train as if they were huge.
    if accumulation_steps > 1:
        optimizer = optax.MultiSteps(optimizer, every_k_schedule=accumulation_steps)

    # Chain with gradient clipping
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optimizer
    )
    
    # Initially, no mask (all 1.0)
    grad_mask = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)
    
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx, grad_mask=grad_mask)

def freeze_layers(state, layer_names=['QuantumCore', 'BitNetCore']):
    """Creates a mask to zero out gradients for specified layers."""
    def map_fn(path, param):
        for name in layer_names:
            if name in path:
                return jnp.zeros_like(param) # Freeze
        return jnp.ones_like(param) # Train
    
    new_mask = jax.tree_util.tree_map_with_path(map_fn, state.params)
    return state.replace(grad_mask=new_mask)

@jax.jit
def train_step(state, batch_x, batch_y):
    """
    Efficient Training Step with Masking and Spike regularization.
    """
    def loss_fn(params):
        logits, spikes = state.apply_fn({'params': params}, batch_x)
        
        # Handle labels
        if batch_y.ndim > 1:
            batch_y_flat = batch_y[:, -1] # Assuming sequence label is at the end
        else:
            batch_y_flat = batch_y
            
        batch_y_flat = jnp.squeeze(batch_y_flat)
        
        # Cross Entropy vs MSE
        if batch_y_flat.dtype in [jnp.int32, jnp.int64]:
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, batch_y_flat).mean()
        else:
            loss = jnp.mean((logits - batch_y_flat) ** 2)
        
        # Regularization: Spike Sparsity (Energy Efficiency)
        # Penalize if neurons fire too much (helps BitNet stability too)
        spike_loss = jnp.mean(spikes) * 1e-3 
        
        total_loss = loss + spike_loss
        return total_loss, logits

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(state.params)
    
    # --- APPLY FREEZING MASK ---
    # Multiply gradients by the mask (0 for frozen, 1 for trainable)
    grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, state.grad_mask)
    
    # Update State (Optax handles accumulation internally if MultiSteps is used)
    state = state.apply_gradients(grads=grads)
    
    return state, loss, logits

def train_epoch(state, train_loader, num_batches=10):
    epoch_loss = []
    # Note: If using accumulation_steps=4, you effectively update weights
    # every 4 calls to train_step. Ensure num_batches is a multiple of accumulation_steps
    # for consistent epochs, though not strictly required.
    
    for _ in range(num_batches):
        batch_x, batch_y = train_loader.get_batch()
        
        # Enforce float32 for CPU stability or bfloat16 for TPU/New GPU
        batch_x = jnp.array(batch_x, dtype=jnp.float32)
        batch_y = jnp.array(batch_y) # Keep labels as is (int or float)
        
        state, loss, _ = train_step(state, batch_x, batch_y)
        epoch_loss.append(loss)
        
    return state, jnp.mean(jnp.array(epoch_loss))