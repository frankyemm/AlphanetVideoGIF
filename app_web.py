import streamlit as st
import os
import sys
import cv2
import numpy as np
import jax
import jax.numpy as jnp
from flax.training import checkpoints
import tempfile

# --- 1. PARCHE DE RUTAS Y CUDNN ---
sys.path.append(os.path.abspath('.'))
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- 2. CONFIGURACIÓN DE JAX ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.40"

# Importamos desde la carpeta funcional
from alphanet_GIF_QW.model import QBitSNN
from alphanet_GIF_QW.train import create_train_state

# --- CONFIGURACIÓN ---
FRAME_SIZE = 64
SEQ_LEN = 32
HIDDEN_DIM = 512
NUM_CLASSES = 50
CKPT_DIR = os.path.abspath('checkpoints')
DATASET_PATH = "./src/UCF-101" 

# Estética de la página
st.set_page_config(page_title="AlphaNet Dashboard", page_icon="🧠", layout="wide")
st.title("🧠 AlphaNet: Inferencia de Video SNN")
st.markdown("Dashboard de análisis para el modelo **Quantum-BitNet-GIF** (Precisión Test: 99.91%).")

# --- 3. CARGA DEL MODELO (Cacheada) ---
@st.cache_resource
def load_alpha_model():
    # Inicializar modelo
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    # Dummy input: (Batch, Time, Features)
    dummy_shape = (1, SEQ_LEN, FRAME_SIZE * FRAME_SIZE * 3)
    state = create_train_state(jax.random.PRNGKey(0), model, dummy_shape)
    
    # Cargar pesos
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    
    # Obtener nombres de clases (Asegurar orden alfabético)
    if os.path.exists(DATASET_PATH):
        all_classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
        target_classes = all_classes[:NUM_CLASSES]
    else:
        target_classes = [f"Clase {i}" for i in range(NUM_CLASSES)]
        
    return state, model, target_classes

try:
    state, model, target_classes = load_alpha_model()
    st.sidebar.success("✅ Modelo AlphaNet Cargado (512-Hidden)")
except Exception as e:
    st.sidebar.error(f"❌ Error al cargar modelo: {e}")

# --- 4. INTERFAZ DE USUARIO ---
uploaded_file = st.file_uploader("Sube un video de UCF-101 (.avi o .mp4)", type=['avi', 'mp4'])

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📺 Video de Entrada")
        st.video(tfile.name)

    # Inferencia
    with st.spinner('🚀 Inferencia BitNet en curso...'):
        cap = cv2.VideoCapture(tfile.name)
        frames = []
        
        # Extraer 32 frames equidistantes para mejor contexto temporal
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames >= SEQ_LEN:
            # Seleccionar frames distribuidos uniformemente
            indices = np.linspace(0, total_frames - 1, SEQ_LEN).astype(int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret: break
                f = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
                f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                f = f.flatten().astype(np.float32) / 255.0
                frames.append(f)
        cap.release()

        if len(frames) == SEQ_LEN:
            # Preparar datos para JAX
            input_data = jnp.array(frames).reshape(1, SEQ_LEN, -1)
            
            # Ejecutar modelo
            logits, spikes = model.apply({'params': state.params}, input_data)
            probs = jax.nn.softmax(logits, axis=-1)[0]
            
            # Métricas
            top_idx = jnp.argmax(probs)
            confidence = probs[top_idx] * 100
            spike_rate = jnp.mean(spikes) * 100

            with col2:
                st.subheader("📊 Análisis de AlphaNet")
                
                m1, m2 = st.columns(2)
                m1.metric("Predicción", target_classes[top_idx])
                m2.metric("Confianza", f"{confidence:.2f}%")
                
                st.write(f"**Eficiencia Energética (Spike Rate):** `{spike_rate:.2f}%`")
                st.progress(int(spike_rate))
                
                # Gráfico Top 5
                st.markdown("---")
                st.write("🎯 **Top 5 Probabilidades:**")
                top5_indices = jnp.argsort(probs)[-5:][::-1]
                for i in top5_indices:
                    st.write(f"- **{target_classes[i]}**: {probs[i]*100:.2f}%")
                    st.progress(float(probs[i]))
        else:
            st.warning(f"El video tiene solo {len(frames)} frames utilizables. Se requieren {SEQ_LEN}.")

    os.unlink(tfile.name)