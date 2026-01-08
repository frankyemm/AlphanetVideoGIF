import os
import sys
from tqdm import tqdm

# --- FIX PARA CUDNN EN JAX ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = (
        os.environ.get('LD_LIBRARY_PATH', '') + ':' +
        os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
    )
    print(f"✅ cuDNN path parcheado.")
except ImportError:
    print("⚠️ No se pudo importar nvidia.cudnn.")

# --- CONFIGURACIÓN CRÍTICA DE JAX ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# Reservamos el 60% para JAX, dejando espacio para DALI y el sistema
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60" 

import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

from alphanet_GIF.model import QBitSNN
from alphanet_GIF.train import create_train_state, train_step
from alphanet_GIF.data import UCF101DALILoader

def main():
    print(f"🚀 AlphaNet GIF (512 Neuronas) en: {jax.devices()[0]}")
    
    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    FRAME_SIZE = 64
    SEQ_LEN = 32         # ⬆️ Contexto ampliado para GIF
    NUM_CLASSES = 50     
    
    # --- 2. HIPERPARÁMETROS (Ajustados para 512 neuronas + GIF) ---
    # Si te da Out of Memory (OOM), baja PHYSICAL_BATCH_SIZE a 8 o 6
    PHYSICAL_BATCH_SIZE = 96    
    ACCUMULATION_STEPS = 4      # Batch Efectivo ~ 128 (128*4/32 = 16, ajustar si OOM)
    learning_rate = 1e-4       
    
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3 
    HIDDEN_DIM = 512            # ⬆️ Capacidad ampliada
    OUTPUT_DIM = NUM_CLASSES
    
    # --- 3. INICIALIZAR LOADER DALI ---
    print(f"📦 Inicializando DALI Loader...")
    train_loader = UCF101DALILoader(
        dataset_dir=DATASET_PATH,
        batch_size=PHYSICAL_BATCH_SIZE,
        num_classes=NUM_CLASSES,
        frame_size=FRAME_SIZE,
        num_frames=SEQ_LEN,
        seed=42
    )
    
    # --- 4. INICIALIZAR MODELO ---
    print(f"🧠 Construyendo AlphaNet GIF (Hidden: {HIDDEN_DIM})...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(42)
    
    # El dummy input ahora debe reflejar las dimensiones de 32 frames
    dummy_x = jnp.ones((1, SEQ_LEN, INPUT_DIM))
    
    state = create_train_state(
        rng, 
        model, 
        dummy_x.shape, 
        learning_rate=learning_rate, 
        accumulation_steps=ACCUMULATION_STEPS
    )
    
    # JIT para máxima velocidad
    @jax.jit
    def train_step_jit(state, batch_x, batch_y):
        return train_step(state, batch_x, batch_y)

    print("⚡ Modelo compilado y listo.")
    
    # --- 5. BUCLE DE ENTRENAMIENTO CON TQDM ---
    NUM_EPOCHS = 50
    
    for epoch in range(NUM_EPOCHS):
        # Barra de progreso visual
        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        epoch_losses = []
        
        while True:
            batch_x, batch_y = train_loader.get_batch()
            
            if batch_x is None:
                break
            
            # Paso de entrenamiento asíncrono
            state, loss, _ = train_step_jit(state, batch_x, batch_y)
            
            # Guardamos la loss para el promedio (sin bloquear la GPU)
            epoch_losses.append(loss)
            
            # Actualizamos la barra de progreso
            if pbar.n % 5 == 0 and len(epoch_losses) > 0:
                # Mostramos la loss del último batch
                pbar.set_postfix({"loss": f"{float(epoch_losses[-1]):.4f}"})
            
            pbar.update(1)

        pbar.close()
        
        # Sincronización única de fin de época
        avg_loss = float(jnp.mean(jnp.array(epoch_losses)))
        print(f"📢 Fin Epoch {epoch+1} -> Loss Promedio: {avg_loss:.4f}")

        # Guardado de seguridad cada 5 épocas
        if (epoch + 1) % 5 == 0:
            CKPT_DIR = os.path.abspath('checkpoints')
            os.makedirs(CKPT_DIR, exist_ok=True)
            checkpoints.save_checkpoint(ckpt_dir=CKPT_DIR, target=state, step=epoch+1, overwrite=True, keep=3)
            print(f"💾 Checkpoint guardado.")

    print("\n✅ Entrenamiento GIF finalizado exitosamente.")

if __name__ == "__main__":
    main()