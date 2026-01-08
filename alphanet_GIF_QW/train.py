import jax
import jax.numpy as jnp
from flax.training import train_state
import optax
from .model import QBitSNN

class TrainState(train_state.TrainState):
    """
    Estado de entrenamiento extendido para incluir máscaras de congelamiento.
    """
    grad_mask: any = None

def create_train_state(rng, model, input_shape, learning_rate=1e-4, total_steps=10000, accumulation_steps=4):
    """
    Inicializa el estado con Optimizador Lion y Gradient Accumulation.
    """
    # 1. Inicialización de parámetros
    variables = model.init(rng, jnp.ones(input_shape))
    params = variables['params']
    
    # 2. Schedule: Warmup extendido para estabilizar el motor 'scan' y GIF
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate / 100,
        peak_value=learning_rate,
        warmup_steps=300,         # Un poco más de warmup para la nueva arquitectura
        decay_steps=total_steps,
        end_value=learning_rate / 1000
    )
    
    # 3. Optimizador LION (Memoria eficiente)
    optimizer = optax.lion(learning_rate=schedule, weight_decay=0.01)
    
    # 4. Gradient Accumulation
    if accumulation_steps > 1:
        optimizer = optax.MultiSteps(optimizer, every_k_schedule=accumulation_steps)

    # 5. Clip de gradientes
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optimizer
    )
    
    grad_mask = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)
    
    return TrainState.create(
        apply_fn=model.apply, params=params, tx=tx, grad_mask=grad_mask
    )

@jax.jit
def train_step(state, batch_x, batch_y):
    """
    Paso de entrenamiento con Regularización de Firing Rate y Variación Temporal.
    """
    def loss_fn(params):
        logits, spikes = state.apply_fn({'params': params}, batch_x)
        y_true = jnp.squeeze(batch_y)
        
        # A. Pérdida Principal (Cross Entropy)
        if y_true.dtype in [jnp.int32, jnp.int64]:
            main_loss = optax.softmax_cross_entropy_with_integer_labels(logits, y_true).mean()
        else:
            main_loss = jnp.mean((logits - y_true) ** 2)
        
        # B. REGULARIZACIÓN EXPERTA (Firing Rate Monitoring)
        # 1. Penalización de Actividad Promedio (Target: 15% de firing rate)
        # Evita neuronas muertas (0%) y neuronas saturadas (100%)
        avg_firing = jnp.mean(spikes) # Actividad global de la SNN
        target_rate = 0.30
        rate_loss = jnp.mean((avg_firing - target_rate)**2) * 0.1
        
        # 2. Regularización de Dispersión Temporal (Varianza)
        # Queremos que los spikes no ocurran todos al mismo tiempo
        temporal_var = jnp.var(spikes, axis=1) # Varianza a través del tiempo
        sparse_loss = -jnp.mean(temporal_var) * 1e-3 # Maximizamos la variación temporal
        
        # C. Total Loss
        total_loss = main_loss + rate_loss + sparse_loss
        
        return total_loss, (main_loss, avg_firing)

    # Cálculo de gradientes con métricas auxiliares
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, (ce_loss, firing_rate)), grads = grad_fn(state.params)
    
    # Aplicar máscara de congelamiento
    grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, state.grad_mask)
    
    # Actualizar pesos
    state = state.apply_gradients(grads=grads)
    
    return state, loss, ce_loss, firing_rate

def train_epoch(state, train_loader):
    """
    Entrenamiento de época devolviendo métricas de salud neuronal.
    """
    epoch_loss = []
    firing_rates = []
    
    while True:
        batch_x, batch_y = train_loader.get_batch()
        if batch_x is None: break
            
        state, loss, ce, fr = train_step(state, batch_x, batch_y)
        epoch_loss.append(ce)
        firing_rates.append(fr)
        
    return state, jnp.mean(jnp.array(epoch_loss)), jnp.mean(jnp.array(firing_rates))