import os
import sys
from tqdm import tqdm

# --- FIX PARA CUDNN ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = (
        os.environ.get('LD_LIBRARY_PATH', '') + ':' +
        os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
    )
    print(f"✅ cuDNN path parcheado.")
except ImportError:
    pass

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60" 

import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

# Asegúrate de que el nombre de tu carpeta sea este:
from alphanet_GIF_QW.model import QBitSNN
from alphanet_GIF_QW.train import create_train_state, train_step
from alphanet_GIF_QW.data import UCF101DALILoader

def main():
    print(f"🚀 AlphaNet Wave-GIF (512 Neuronas) en: {jax.devices()[0]}")
    
    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    FRAME_SIZE, SEQ_LEN = 64, 32         
    NUM_CLASSES, HIDDEN_DIM = 50, 512
    
    # --- 2. HIPERPARÁMETROS ---
    PHYSICAL_BATCH_SIZE = 32    
    ACCUMULATION_STEPS = 2      
    learning_rate = 1e-4       
    
    # --- 3. LOADER DALI ---
    train_loader = UCF101DALILoader(
        dataset_dir=DATASET_PATH,
        batch_size=PHYSICAL_BATCH_SIZE,
        num_classes=NUM_CLASSES,
        frame_size=FRAME_SIZE,
        num_frames=SEQ_LEN,
        seed=42
    )
    
    # --- 4. INICIALIZAR MODELO ---
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(42)
    dummy_x = jnp.ones((1, SEQ_LEN, FRAME_SIZE * FRAME_SIZE * 3))
    
    state = create_train_state(
        rng, model, dummy_x.shape, 
        learning_rate=learning_rate, 
        accumulation_steps=ACCUMULATION_STEPS
    )
    
    @jax.jit
    def train_step_jit(state, batch_x, batch_y):
        return train_step(state, batch_x, batch_y)

    print("⚡ Motor Wave-GIF compilado. Iniciando entrenamiento...")
    
    # --- 5. BUCLE DE ENTRENAMIENTO ---
    for epoch in range(50):
        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/50", unit="batch")
        epoch_losses = []
        epoch_spikes = []
        
        while True:
            batch_x, batch_y = train_loader.get_batch()
            if batch_x is None: break
            
            # Recibimos 4 valores: state, total_loss, ce_loss (para log), firing_rate
            state, _, ce_loss, firing_rate = train_step_jit(state, batch_x, batch_y)
            
            epoch_losses.append(ce_loss)
            epoch_spikes.append(firing_rate)
            
            if pbar.n % 2 == 0:
                pbar.set_postfix({
                    "loss": f"{float(ce_loss):.4f}", 
                    "spikes": f"{float(firing_rate)*100:.1f}%"
                })
            pbar.update(1)

        pbar.close()
        
        # Corregido el nombre de la variable de promedios
        avg_loss = np.mean(epoch_losses)
        avg_spikes = np.mean(epoch_spikes)
        print(f"📢 Epoch {epoch+1} Finalizada -> Loss: {avg_loss:.4f} | Spikes: {avg_spikes*100:.1f}%")

        if (epoch + 1) % 5 == 0:
            CKPT_DIR = os.path.abspath('checkpoints')
            os.makedirs(CKPT_DIR, exist_ok=True)
            checkpoints.save_checkpoint(ckpt_dir=CKPT_DIR, target=state, step=epoch+1, overwrite=True, keep=3)
            print(f"💾 Checkpoint Wave-GIF guardado en {CKPT_DIR}")

if __name__ == "__main__":
    main()