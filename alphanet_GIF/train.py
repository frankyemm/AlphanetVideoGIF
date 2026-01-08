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
    Inicializa el estado del modelo con optimizador Lion y Gradient Accumulation.
    """
    # 1. Inicialización de parámetros
    variables = model.init(rng, jnp.ones(input_shape))
    params = variables['params']
    
    # 2. Schedule: Warmup inicial para estabilizar los voltajes y la fatiga neuronal
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=learning_rate / 100,
        peak_value=learning_rate,
        warmup_steps=200,         # Pasos de "calentamiento" para la dinámica GIF
        decay_steps=total_steps,
        end_value=learning_rate / 1000
    )
    
    # 3. Optimizador LION: Mucho más eficiente en memoria que AdamW (ideal para 4GB VRAM)
    optimizer = optax.lion(learning_rate=schedule, weight_decay=0.01)
    
    # 4. Gradient Accumulation: Permite batches virtuales grandes
    if accumulation_steps > 1:
        optimizer = optax.MultiSteps(optimizer, every_k_schedule=accumulation_steps)

    # 5. Cadena de transformaciones (Clip de gradientes para evitar explosiones en SNN)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optimizer
    )
    
    # Crear máscara de gradientes inicial (todo en 1.0 para entrenar todo)
    grad_mask = jax.tree_util.tree_map(lambda x: jnp.ones_like(x), params)
    
    return TrainState.create(
        apply_fn=model.apply, 
        params=params, 
        tx=tx, 
        grad_mask=grad_mask
    )

def freeze_layers(state, layer_names=['QuantumCore']):
    """Crea una máscara para congelar capas específicas."""
    def map_fn(path, param):
        path_str = "".join([str(p) for p in path])
        for name in layer_names:
            if name in path_str:
                return jnp.zeros_like(param)
        return jnp.ones_like(param)
    
    new_mask = jax.tree_util.tree_map_with_path(map_fn, state.params)
    return state.replace(grad_mask=new_mask)

@jax.jit
def train_step(state, batch_x, batch_y):
    """
    Paso de entrenamiento único con propagación de gradientes.
    """
    def loss_fn(params):
        # El modelo ahora devuelve logits y historial de spikes
        logits, spikes = state.apply_fn({'params': params}, batch_x)
        
        # Ajuste de dimensiones para las etiquetas (DALI entrega [Batch, 1])
        y_true = jnp.squeeze(batch_y)
        
        # Función de pérdida: Cross Entropy para clasificación
        if y_true.dtype in [jnp.int32, jnp.int64]:
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, y_true).mean()
        else:
            # Fallback a MSE si son etiquetas suaves
            loss = jnp.mean((logits - y_true) ** 2)
        
        # Regularización de Spikes: Incentiva la eficiencia energética (esparsidad)
        # Es clave en GIF para que la adaptación 'w' sea relevante
        spike_loss = jnp.mean(spikes) * 1e-4 
        
        total_loss = loss + spike_loss
        return total_loss, logits

    # Cálculo de gradientes
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(state.params)
    
    # Aplicar máscara de gradientes (Congelamiento)
    grads = jax.tree_util.tree_map(lambda g, m: g * m, grads, state.grad_mask)
    
    # Actualizar estado (Optax gestiona la acumulación si se configuró MultiSteps)
    state = state.apply_gradients(grads=grads)
    
    return state, loss, logits

def train_epoch(state, train_loader):
    """
    Lógica de entrenamiento para una época completa usando el loader de DALI.
    """
    epoch_loss = []
    
    while True:
        batch_x, batch_y = train_loader.get_batch()
        if batch_x is None:
            break
            
        state, loss, _ = train_step(state, batch_x, batch_y)
        epoch_loss.append(loss)
        
    return state, jnp.mean(jnp.array(epoch_loss))