import os
import sys

# --- FIX PARA CUDNN EN JAX ---
# Esto ayuda a que JAX encuentre la librería instalada por pip
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
    print(f"✅ cuDNN path parcheado: {os.path.dirname(nvidia.cudnn.__file__)}")
except ImportError:
    print("⚠️ No se pudo importar nvidia.cudnn, JAX podría fallar si no tiene aceleración.")

# --- CONFIGURACIÓN CRÍTICA DE JAX ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.80" 

import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

# Importamos tu modelo y utilidades
from alphanet.model import QBitSNN
from alphanet.train import create_train_state, train_step

# --- CAMBIO: Importamos el nuevo Loader de DALI ---
from alphanet.data import UCF101DALILoader

def main():
    print(f"Dispositivo JAX activo: {jax.devices()[0]}")
    
    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    FRAME_SIZE = 64
    SEQ_LEN = 16        
    NUM_CLASSES = 50     
    
    # --- 2. HIPERPARÁMETROS (Optimizados para DALI) ---
    # Al no usar CPU, podemos subir un poco el batch si la VRAM aguanta.
    # Si te da OOM, baja PHYSICAL_BATCH_SIZE a 4.
    PHYSICAL_BATCH_SIZE = 8    
    ACCUMULATION_STEPS = 8     # Batch Efectivo = 64
    learning_rate = 1e-4       # Ajustado para estabilidad
    
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3 
    HIDDEN_DIM = 256
    OUTPUT_DIM = NUM_CLASSES
    
    # --- 3. INICIALIZAR LOADER DALI ---
    print(f"Inicializando Pipeline NVIDIA DALI desde: {DATASET_PATH}")
    # Nota: DALI baraja internamente (random_shuffle=True en el loader)
    train_loader = UCF101DALILoader(
        dataset_dir=DATASET_PATH,
        batch_size=PHYSICAL_BATCH_SIZE,
        num_classes=NUM_CLASSES,
        frame_size=FRAME_SIZE,
        num_frames=SEQ_LEN,
        seed=42
    )
    
    print(f"Loader listo. Batches por época aprox: {len(train_loader)}")

    # --- 4. INICIALIZAR MODELO ---
    print("Inicializando AlphaNet (QBitSNN)...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(42)
    
    # Dummy input (Shape: 1, Time, Features)
    dummy_x = jnp.ones((1, SEQ_LEN, INPUT_DIM))
    
    state = create_train_state(
        rng, 
        model, 
        dummy_x.shape, 
        learning_rate=learning_rate, 
        accumulation_steps=ACCUMULATION_STEPS
    )
    
    print("Modelo compilado y listo.")
    
    # --- 5. BUCLE DE ENTRENAMIENTO (Estilo DALI) ---
    NUM_EPOCHS = 50
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        epoch_losses = []
        step = 0
        
        # Reiniciamos el iterador de DALI al inicio de cada época
        #train_loader.reset()
        
        while True:
            # Obtener batch directo en GPU
            # Ya no necesitamos convertir a jnp.array, ¡ya viene así!
            batch_x, batch_y = train_loader.get_batch()
            
            # Si DALI devuelve None, se acabó la época
            if batch_x is None:
                break
            
            # Paso de entrenamiento
            state, loss, logits = train_step(state, batch_x, batch_y)
            
            # Logging
            loss_val = float(loss)
            epoch_losses.append(loss_val)
            
            if step % 10 == 0:
                print(f"  Step {step} | Loss: {loss_val:.4f}", end='\r')
            
            step += 1

        avg_loss = np.mean(epoch_losses)
        print(f"\nFin Epoch {epoch+1} -> Loss Promedio: {avg_loss:.4f}")

        # Guardado de seguridad cada 5 épocas
        if (epoch + 1) % 5 == 0:
            CKPT_DIR = os.path.abspath('checkpoints')
            if not os.path.exists(CKPT_DIR): os.makedirs(CKPT_DIR)
            checkpoints.save_checkpoint(ckpt_dir=CKPT_DIR, target=state, step=epoch+1, overwrite=True, keep=3)
            print(f"Checkpoint guardado en epoch {epoch+1}")

    print("\nEntrenamiento finalizado exitosamente.")

if __name__ == "__main__":
    main()