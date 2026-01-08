import os
import sys

# --- 1. PARCHE PARA CUDNN ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60"

import cv2
import numpy as np
import jax
import jax.numpy as jnp
from flax.training import checkpoints
from alphanet.model import QBitSNN
from alphanet.train import create_train_state

# --- CONFIGURACIÓN DE USUARIO (Actualizada) ---
# Prueba con Biking
INPUT_VIDEO_PATH = "./src/UCF-101/Biking/v_Biking_g01_c01.avi" 
OUTPUT_VIDEO_PATH = "atencion_ia_512_32_biking.mp4"
CKPT_DIR = os.path.abspath('checkpoints')

# Parámetros (DEBEN COINCIDIR CON TU ÚLTIMO ENTRENAMIENTO)
FRAME_SIZE = 64
SEQ_LEN = 32          # ⬆️ Cambiado a 32
HIDDEN_DIM = 512      # ⬆️ Cambiado a 512
NUM_CLASSES = 50      # ⬆️ Cambiado a 50

def generate_live_heatmap():
    print(f"🚀 Visualizando AlphaNet 512 en: {jax.devices()[0]}")
    
    # Inicializar modelo
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(0)
    dummy_x = jnp.ones((1, SEQ_LEN, FRAME_SIZE * FRAME_SIZE * 3))
    state = create_train_state(rng, model, dummy_x.shape)
    
    # Cargar pesos
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print("❌ Error: No se encontró el checkpoint de 512 neuronas.")
        return
    print("✅ Pesos de 512 neuronas cargados.")

    # --- FUNCIÓN DE SALIENCIA ---
    @jax.jit
    def compute_saliency(params, video_batch):
        def loss_fn(input_x):
            logits, _ = model.apply({'params': params}, input_x)
            # Maximizamos la confianza de la clase con más probabilidad
            return jnp.max(logits)
        
        return jax.grad(loss_fn)(video_batch)

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened(): return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))

    buffer = []
    raw_buffer = []
    
    print(f"🎥 Procesando: {INPUT_VIDEO_PATH}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        raw_buffer.append(frame)
        
        # Preproceso
        p_frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
        p_frame = cv2.cvtColor(p_frame, cv2.COLOR_BGR2RGB)
        p_frame = p_frame.flatten().astype(np.float32) / 255.0
        buffer.append(p_frame)
        
        if len(buffer) > SEQ_LEN:
            buffer.pop(0)
            raw_buffer.pop(0)
            
        if len(buffer) == SEQ_LEN:
            input_jax = jnp.array(buffer).reshape(1, SEQ_LEN, -1)
            
            # Calcular gradientes (Atención)
            grads = compute_saliency(state.params, input_jax)
            
            # Extraer mapa del último frame
            # Tomamos el valor absoluto y promediamos canales de color
            last_grad = jnp.abs(grads[0, -1, :]).reshape(FRAME_SIZE, FRAME_SIZE, 3)
            heatmap = jnp.mean(last_grad, axis=-1)
            
            # Normalizar para OpenCV
            h_max = jnp.max(heatmap) + 1e-8
            heatmap_norm = np.array(heatmap / h_max * 255).astype(np.uint8)
            
            # Aplicar color y redimensionar
            heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
            heatmap_big = cv2.resize(heatmap_color, (width, height))
            
            # Unir original y atención
            combined = np.hstack((raw_buffer[-1], heatmap_big))
            out.write(combined)
            print(f"Frame procesado...", end='\r')

    cap.release()
    out.release()
    print(f"\n✅ Visualización guardada en: {OUTPUT_VIDEO_PATH}")

if __name__ == "__main__":
    generate_live_heatmap()