import os
import sys
import cv2
import numpy as np
import jax
import jax.numpy as jnp
from flax.training import checkpoints

# --- 1. PARCHE PARA CUDNN & RUTAS ---
# Sincronizamos con la carpeta que funcionó en evaluate.py
sys.path.append(os.path.abspath('.'))

try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- 2. CONFIGURACIÓN DE MEMORIA ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.90" 

# IMPORTANTE: Importar desde la carpeta que funcionó en el evaluate
from alphanet_GIF_QW.model import QBitSNN
from alphanet_GIF_QW.train import create_train_state

# --- 3. CONFIGURACIÓN DEL MODELO ---
INPUT_VIDEO_PATH = "testeo.mp4" 
OUTPUT_VIDEO_PATH = "vision_ia_alphanet_GIF.mp4"
CKPT_DIR = os.path.abspath('checkpoints')

FRAME_SIZE = 64
SEQ_LEN = 32      # Sincronizado con entrenamiento
HIDDEN_DIM = 512
NUM_CLASSES = 50
INPUT_FEATS = FRAME_SIZE * FRAME_SIZE * 3

def generate_live_heatmap():
    print(f"🚀 Iniciando Visión IA en: {jax.devices()[0]}")
    
    # Inicializar modelo (La arquitectura 512 interna se define en model.py)
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(0)
    
    # Dummy input para inicializar formas: (Batch, Time, Flattened)
    dummy_shape = (1, SEQ_LEN, INPUT_FEATS)
    state = create_train_state(rng, model, dummy_shape)
    
    # Cargar los pesos del checkpoint
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print(f"❌ ERROR: No se encontró el checkpoint en {CKPT_DIR}"); return
    print("✅ Pesos de AlphaNet (512-Bottleneck) cargados correctamente.")

    # --- MOTOR DE ATENCIÓN (GRAD-CAM) ---
    # Calculamos el gradiente de la clase ganadora respecto a los píxeles
    @jax.jit
    def compute_saliency(params, video_batch):
        def loss_fn(input_x):
            logits, _ = model.apply({'params': params}, input_x)
            return jnp.max(logits[0]) # Maximizar la confianza de la predicción
        
        # El gradiente nos dirá qué píxeles influyeron más en la decisión
        return jax.grad(loss_fn)(video_batch)

    # --- PROCESAMIENTO DE VIDEO ---
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Error al abrir video: {INPUT_VIDEO_PATH}"); return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Salida side-by-side (Original | Heatmap)
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))

    buffer = []
    raw_frames = []
    
    print(f"📽️ Procesando video: {width}x{height} a {fps} FPS")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        raw_frames.append(frame)
        
        # Preprocesamiento manual idéntico al TestLoader
        p_frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
        p_frame = cv2.cvtColor(p_frame, cv2.COLOR_BGR2RGB)
        p_frame = p_frame.flatten().astype(np.float32) / 255.0
        buffer.append(p_frame)

        # Mantener solo los últimos SEQ_LEN frames
        if len(buffer) > SEQ_LEN:
            buffer.pop(0)
            raw_frames.pop(0)

        if len(buffer) == SEQ_LEN:
            input_jax = jnp.array(buffer).reshape(1, SEQ_LEN, -1)
            
            # 1. Obtener gradientes
            grads = compute_saliency(state.params, input_jax)
            
            # 2. Generar Heatmap del último frame
            # Tomamos el valor absoluto del gradiente y colapsamos los canales RGB
            saliency = jnp.abs(grads[0, -1]).reshape(FRAME_SIZE, FRAME_SIZE, 3)
            heatmap = jnp.max(saliency, axis=-1)
            
            # Normalización robusta para visualización
            heatmap_np = np.array(heatmap)
            h_min, h_max = heatmap_np.min(), heatmap_np.max()
            heatmap_np = (heatmap_np - h_min) / (h_max - h_min + 1e-8)
            heatmap_np = np.uint8(255 * heatmap_np)
            
            # 3. Estética: Color Jet y Resize
            heatmap_color = cv2.applyColorMap(heatmap_np, cv2.COLORMAP_JET)
            heatmap_big = cv2.resize(heatmap_color, (width, height), interpolation=cv2.INTER_LINEAR)
            
            # Superposición (Overlay)
            alpha = 1
            overlay = cv2.addWeighted(raw_frames[-1], 1-alpha, heatmap_big, alpha, 0)
            
            # Combinar original y resultado
            combined = np.hstack((raw_frames[-1], overlay))
            out.write(combined)
            
            print(f"   Generando frames... ", end='\r')

    cap.release()
    out.release()
    print(f"\n✨ ¡Análisis completado! Video guardado: {os.path.abspath(OUTPUT_VIDEO_PATH)}")

if __name__ == "__main__":
    generate_live_heatmap()