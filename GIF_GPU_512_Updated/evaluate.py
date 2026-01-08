import os
import sys

# --- 1. PARCHE PARA CUDNN ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- 2. CONFIGURACIÓN DE MEMORIA ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.40" 

import jax
import jax.numpy as jnp
import numpy as np
import glob
import random
from flax.training import checkpoints
from sklearn.metrics import confusion_matrix, classification_report

# Importaciones de NVIDIA DALI
from nvidia.dali import pipeline_def, fn, types
from nvidia.dali.plugin.base_iterator import LastBatchPolicy
from nvidia.dali.plugin.jax import DALIGenericIterator

# Asegúrate de que el path apunte a tu carpeta actualizada
from alphanet_GIF_updated.model import QBitSNN
from alphanet_GIF_updated.train import create_train_state

# --- 3. LOADER PARA EVALUACIÓN ---
class TestDALILoader:
    def __init__(self, video_paths, labels, batch_size=16, frame_size=64, num_frames=32):
        self.batch_size = batch_size
        self.video_files = video_paths
        self.labels = labels
        self.num_frames = num_frames
        
        print(f"📦 [TestLoader] Cargando {len(video_paths)} videos para test...")

        @pipeline_def
        def eval_pipeline():
            video, label = fn.readers.video(
                device="gpu", filenames=self.video_files, labels=self.labels,         
                sequence_length=num_frames, shard_id=0, num_shards=1,
                random_shuffle=False, name="Reader"
            )
            video = fn.resize(video, size=(frame_size, frame_size))
            video = fn.crop_mirror_normalize(
                video, dtype=types.FLOAT, output_layout="FHWC",
                mean=[0.], std=[255.]
            )
            return video, label

        self.pipe = eval_pipeline(batch_size=batch_size, num_threads=2, device_id=0)
        self.pipe.build()
        self.iterator = DALIGenericIterator(
            [self.pipe], ['videos', 'labels'], reader_name="Reader",
            last_batch_policy=LastBatchPolicy.DROP 
        )

    def get_batch(self):
        try:
            data = next(self.iterator)
            batch_data = data[0] if isinstance(data, list) else data
            videos_jax = batch_data['videos']
            labels_jax = batch_data['labels'].reshape(-1)
            b, t, h, w, c = videos_jax.shape
            # Flatten para el modelo: (B, T, H*W*C)
            return videos_jax.reshape(b, t, -1), labels_jax
        except StopIteration:
            return None, None

def evaluate():
    print(f"🚀 Iniciando Evaluación AlphaNet en: {jax.devices()[0]}")

    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    CKPT_DIR = os.path.abspath('checkpoints')
    FRAME_SIZE = 64
    SEQ_LEN = 32         
    NUM_CLASSES = 50 
    HIDDEN_DIM = 512
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3
    EVAL_BATCH_SIZE = 16 

    # --- 2. PREPARACIÓN DEL SPLIT (Mismo que en entrenamiento) ---
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    target_classes = all_classes[:NUM_CLASSES]
    class_to_idx = {cls: idx for idx, cls in enumerate(target_classes)}

    all_videos, all_labels = [], []
    for class_name in target_classes:
        videos = sorted(glob.glob(os.path.join(DATASET_PATH, class_name, "*.avi")))
        for v in videos:
            all_videos.append(v)
            all_labels.append(class_to_idx[class_name])

    data_pairs = list(zip(all_videos, all_labels))
    random.seed(42) 
    random.shuffle(data_pairs)
    split_idx = int(len(data_pairs) * 0.8)
    test_videos, test_labels = zip(*data_pairs[split_idx:])
    
    # --- 3. INICIALIZAR LOADER Y MODELO ---
    test_loader = TestDALILoader(test_videos, test_labels, EVAL_BATCH_SIZE, FRAME_SIZE, SEQ_LEN)
    
    print("🧠 Reconstruyendo modelo GIF + Scan...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    dummy_x = jnp.ones((1, SEQ_LEN, INPUT_DIM))
    state = create_train_state(jax.random.PRNGKey(0), model, dummy_x.shape)
    
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print("❌ Error: No se encontró ningún checkpoint en la carpeta.")
        return

    # --- 4. BUCLE DE INFERENCIA ---
    @jax.jit
    def predict_step(state, batch_x):
        logits, _ = state.apply_fn({'params': state.params}, batch_x)
        return jnp.argmax(logits, axis=-1)

    print("⚡ Procesando inferencia en GPU...")
    all_preds, all_true = [], []

    while True:
        batch_x, batch_y = test_loader.get_batch()
        if batch_x is None: break
        
        preds = predict_step(state, batch_x)
        all_preds.extend(np.array(preds))
        all_true.extend(np.array(batch_y))

    # --- 5. CÁLCULO DE MÉTRICAS ---
    y_pred, y_true = np.array(all_preds), np.array(all_true)
    acc = np.mean(y_pred == y_true)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=target_classes)

    print("\n" + "="*35)
    print(f"🎯 PRECISIÓN FINAL: {acc * 100:.2f}%")
    print("="*35)
    print(report)

    # --- 6. EXPORTACIÓN DE RESULTADOS ---
    # A. Guardar reporte detallado y matriz en TXT
    with open('evaluation_full_report.txt', 'w') as f:
        f.write("=== REPORTE DE EVALUACIÓN ALPHANET GIF ===\n")
        f.write(f"Precisión Global: {acc * 100:.2f}%\n\n")
        f.write("DETALLE POR CLASE:\n")
        f.write(report)
        f.write("\n\nMATRIZ DE CONFUSIÓN (TEXTO):\n")
        f.write(np.array2string(cm, separator=', '))

    # B. Guardar matriz en CSV para Excel/Análisis
    # Añadimos encabezados para que sea más fácil de leer
    header = ",".join(target_classes)
    np.savetxt('confusion_matrix.csv', cm, delimiter=',', fmt='%d', header=header, comments='')

    print("\n✅ Archivos generados correctamente:")
    print("   - evaluation_full_report.txt (Lectura humana)")
    print("   - confusion_matrix.csv (Para análisis de datos)")

if __name__ == "__main__":
    evaluate()