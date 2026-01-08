import os
import sys

# --- 1. PARCHE PARA CUDNN (Vital para que funcione en tu entorno actual) ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- 2. CONFIGURACIÓN DE MEMORIA ---
# Evita que JAX acapare toda la VRAM y deje morir a OpenCV
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60"

import cv2
import numpy as np
import jax
import jax.numpy as jnp
from flax.training import checkpoints
from alphanet.model import QBitSNN
from alphanet.train import create_train_state

# --- CONFIGURACIÓN DE USUARIO ---
# IMPORTANTE: Asegúrate de que esta ruta exista. 
# Si quieres probar otra clase, cambia la ruta.
INPUT_VIDEO_PATH = "./src/UCF-101/BalanceBeam/v_BalanceBeam_g01_c01.avi" 
OUTPUT_VIDEO_PATH = "vision_ia_gpu_balancebeam.mp4"
CKPT_DIR = os.path.abspath('checkpoints')

# Parámetros del modelo (Deben coincidir con main_run.py)
FRAME_SIZE = 64
SEQ_LEN = 16
HIDDEN_DIM = 512
NUM_CLASSES = 50

def generate_live_heatmap():
    print(f"Dispositivo JAX activo: {jax.devices()[0]}")
    print(f"1. Cargando modelo desde {CKPT_DIR}...")
    
    # Inicializar modelo
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(0)
    dummy_x = jnp.ones((1, SEQ_LEN, FRAME_SIZE * FRAME_SIZE * 3))
    state = create_train_state(rng, model, dummy_x.shape)
    
    # Cargar pesos entrenados
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print("❌ Error: No se encontró el checkpoint.")
        return
    print("✅ Modelo cargado correctamente.")

    # --- FUNCIÓN GRAD-CAM (Compilada) ---
    @jax.jit
    def compute_saliency_batch(params, video_batch):
        # Función de pérdida interna para maximizar la clase predicha
        def loss_fn(input_x):
            logits, _ = model.apply({'params': params}, input_x)
            idx = jnp.argmax(logits) 
            return logits[0, idx]
        
        # Gradiente de la salida respecto a la entrada (pixel importance)
        grads = jax.grad(loss_fn)(video_batch)
        return grads

    # --- PROCESAMIENTO DE VIDEO ---
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ No se pudo abrir el video: {INPUT_VIDEO_PATH}")
        print("Verifica que la ruta en 'INPUT_VIDEO_PATH' sea correcta.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Video de salida (Doble ancho para side-by-side)
    out_width = width * 2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (out_width, height))

    print(f"2. Generando video de atención: {width}x{height} a {fps} FPS")
    
    buffer = []        # Para la IA
    raw_buffer = []    # Para mostrar
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        raw_buffer.append(frame)
        
        # Preprocesamiento (Igual que en DALI pero manual)
        p_frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
        p_frame = cv2.cvtColor(p_frame, cv2.COLOR_BGR2RGB)
        p_frame = p_frame.flatten().astype(np.float32) / 255.0
        buffer.append(p_frame)
        
        # Ventana deslizante
        if len(buffer) > SEQ_LEN:
            buffer.pop(0)
            raw_buffer.pop(0)
            
        if len(buffer) == SEQ_LEN:
            input_jax = jnp.array(buffer).reshape(1, SEQ_LEN, -1)
            
            # 1. Calcular dónde mira la IA
            grads = compute_saliency_batch(state.params, input_jax)
            
            # 2. Convertir gradientes a Mapa de Calor
            # Usamos el gradiente del último frame de la secuencia
            last_frame_grad = jnp.abs(grads[0, -1, :]).reshape(FRAME_SIZE, FRAME_SIZE, 3)
            heatmap = jnp.max(last_frame_grad, axis=-1)
            
            heatmap_np = np.array(heatmap)
            
            # Normalización robusta para visualización
            heatmap_np = (heatmap_np - heatmap_np.min()) / (heatmap_np.max() - heatmap_np.min() + 1e-8)
            heatmap_np = np.uint8(255 * heatmap_np)
            
            # Aplicar color rojo-amarillo-azul
            heatmap_color = cv2.applyColorMap(heatmap_np, cv2.COLORMAP_JET)
            
            # Escalar al tamaño original
            heatmap_big = cv2.resize(heatmap_color, (width, height), interpolation=cv2.INTER_NEAREST)
            
            # 3. Combinar
            combined = np.hstack((raw_buffer[-1], heatmap_big))
            out.write(combined)
            
            if frame_idx % 10 == 0:
                print(f"   Procesando frame {frame_idx}...", end='\r')
        
        frame_idx += 1

    cap.release()
    out.release()
    print(f"\n✅ ¡Listo! Video guardado en: {os.path.abspath(OUTPUT_VIDEO_PATH)}")

if __name__ == "__main__":
    generate_live_heatmap()