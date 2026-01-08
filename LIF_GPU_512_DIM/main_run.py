import os
import sys
import time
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
# Bajamos un poco a 0.75 porque 512 neuronas + 32 frames ocupan mucha VRAM
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"

import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

from alphanet.model import QBitSNN
from alphanet.train import create_train_state, train_step
from alphanet.data import UCF101DALILoader

def main():
    device = jax.devices()[0]
    print(f"🚀 AlphaNet EXPANDIDA en: {device}")

    # --- 1. CONFIGURACIÓN (NIVEL SUPERIOR) ---
    DATASET_PATH = "./src/UCF-101"
    FRAME_SIZE = 64
    SEQ_LEN = 32          # ⬆️ DUPLICADO: Mejor contexto para saltos/acciones rápidas
    NUM_CLASSES = 50
    HIDDEN_DIM = 512      # ⬆️ DUPLICADO: Más capacidad de memorización para 50 clases

    # --- 2. HIPERPARÁMETROS (AJUSTE DE VRAM) ---
    # Nota: Si te da OOM (Out of Memory), baja PHYSICAL_BATCH_SIZE a 8
    PHYSICAL_BATCH_SIZE = 12     
    ACC_STEPS = 5                # Batch efectivo ~ 60
    LEARNING_RATE = 1e-4

    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3

    # --- 3. DALI LOADER ---
    print(f"📦 Cargando DALI (Contexto: {SEQ_LEN} frames)...")
    train_loader = UCF101DALILoader(
        dataset_dir=DATASET_PATH,
        batch_size=PHYSICAL_BATCH_SIZE,
        num_classes=NUM_CLASSES,
        frame_size=FRAME_SIZE,
        num_frames=SEQ_LEN,
        seed=42
    )

    # --- 4. MODELO ---
    print(f"🧠 Inicializando QBitSNN (Hidden: {HIDDEN_DIM})...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(42)
    dummy_x = jnp.ones((PHYSICAL_BATCH_SIZE, SEQ_LEN, INPUT_DIM))

    state = create_train_state(rng, model, dummy_x.shape, learning_rate=LEARNING_RATE, accumulation_steps=ACC_STEPS)
    
    @jax.jit
    def train_step_jit(state, batch_x, batch_y):
        return train_step(state, batch_x, batch_y)

    print("⚡ Modelo compilado y listo para el entrenamiento.")

    # --- 5. ENTRENAMIENTO CON VISUALIZACIÓN ---
    NUM_EPOCHS = 50

    for epoch in range(NUM_EPOCHS):
        # Barra de progreso visual
        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        losses = []

        while True:
            batch_x, batch_y = train_loader.get_batch()
            if batch_x is None:
                break

            state, loss, _ = train_step_jit(state, batch_x, batch_y)
            losses.append(loss)
            
            # Actualizar barra cada 10 pasos (para no saturar la CPU)
            if pbar.n % 10 == 0 and len(losses) > 0:
                # OJO: Solo mostramos el último valor sin bloquear (async)
                pbar.set_postfix({"loss": f"{losses[-1]:.4f}"})
            
            pbar.update(1)

        pbar.close()

        # Sincronización única al final de la época
        epoch_loss = float(jnp.array(losses).mean())
        print(f"📢 Fin Epoch {epoch+1} -> Loss Promedio: {epoch_loss:.4f}")

        # Checkpoint
        if (epoch + 1) % 5 == 0:
            ckpt_dir = os.path.abspath("checkpoints")
            checkpoints.save_checkpoint(ckpt_dir=ckpt_dir, target=state, step=epoch+1, overwrite=True, keep=3)
            print(f"💾 Checkpoint guardado.")

    print("\n✅ Entrenamiento finalizado exitosamente.")

if __name__ == "__main__":
    main()