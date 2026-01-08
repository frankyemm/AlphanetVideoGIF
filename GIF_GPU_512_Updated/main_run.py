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
# 60% es prudente para dejar espacio a DALI y la compilación de XLA
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60" 

import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

# Asegúrate de que el nombre del paquete sea el correcto (alphanet_GIF_updated)
from alphanet_GIF_updated.model import QBitSNN
from alphanet_GIF_updated.train import create_train_state, train_step
from alphanet_GIF_updated.data import UCF101DALILoader

def main():
    print(f"🚀 AlphaNet GIF (512 Neuronas + Scan + Regularización) en: {jax.devices()[0]}")
    
    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    FRAME_SIZE = 64
    SEQ_LEN = 32         
    NUM_CLASSES = 50     
    
    # --- 2. HIPERPARÁMETROS ---
    # Nota: Batch de 96 es ambicioso para una 1050 de 4GB con 512 neuronas.
    # Si te da OOM (Out of Memory), bájalo a 32 o 24.
    PHYSICAL_BATCH_SIZE = 32    
    ACCUMULATION_STEPS = 2      # Batch Efectivo = 64
    learning_rate = 1e-4       
    
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3 
    HIDDEN_DIM = 512            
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
    
    # --- 5. BUCLE DE ENTRENAMIENTO ---
    NUM_EPOCHS = 50
    
    for epoch in range(NUM_EPOCHS):
        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        epoch_losses = []
        epoch_spikes = []
        
        while True:
            batch_x, batch_y = train_loader.get_batch()
            
            if batch_x is None:
                break
            
            # --- CAMBIO CRÍTICO: Recibimos los 4 valores del nuevo train_step ---
            state, total_loss, ce_loss, firing_rate = train_step_jit(state, batch_x, batch_y)
            
            epoch_losses.append(ce_loss)
            epoch_spikes.append(firing_rate)
            
            # Actualizamos la barra con la Loss y la Tasa de Disparo (Spikes)
            if pbar.n % 2 == 0:
                pbar.set_postfix({
                    "loss": f"{float(ce_loss):.4f}", 
                    "spikes": f"{float(firing_rate)*100:.1f}%"
                })
            
            pbar.update(1)

        pbar.close()
        
        avg_loss = float(jnp.mean(jnp.array(epoch_loss))) if 'epoch_loss' in locals() else float(np.mean(epoch_losses))
        avg_spikes = float(jnp.mean(jnp.array(epoch_spikes)))
        
        print(f"📢 Fin Epoch {epoch+1} -> Loss: {avg_loss:.4f} | Avg Spikes: {avg_spikes*100:.1f}%")

        # Guardado de seguridad cada 5 épocas
        if (epoch + 1) % 5 == 0:
            CKPT_DIR = os.path.abspath('checkpoints')
            os.makedirs(CKPT_DIR, exist_ok=True)
            checkpoints.save_checkpoint(ckpt_dir=CKPT_DIR, target=state, step=epoch+1, overwrite=True, keep=3)
            print(f"💾 Checkpoint guardado.")

    print("\n✅ Entrenamiento AlphaNet GIF Profesional finalizado.")

if __name__ == "__main__":
    main()