import os
import sys

# --- FIX PARA CUDNN ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- CONFIGURACIÓN DE MEMORIA ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.70" 

import jax
import jax.numpy as jnp
import numpy as np
import glob
import random
from tqdm import tqdm
from flax.training import checkpoints
from sklearn.metrics import confusion_matrix, classification_report

# Importaciones de NVIDIA DALI
from nvidia.dali import pipeline_def, fn, types
from nvidia.dali.plugin.base_iterator import LastBatchPolicy
from nvidia.dali.plugin.jax import DALIGenericIterator

from alphanet.model import QBitSNN
from alphanet.train import create_train_state

# --- LOADER PARA TEST (Actualizado a 32 frames) ---
class TestDALILoader:
    def __init__(self, video_paths, labels, batch_size=8, frame_size=64, num_frames=32):
        self.batch_size = batch_size
        self.video_files = video_paths
        self.labels = labels
        self.num_frames = num_frames
        
        print(f"[TestLoader] Cargando {len(video_paths)} videos en GPU (Contexto: {num_frames} frames)...")

        @pipeline_def
        def eval_pipeline():
            video, label = fn.readers.video(
                device="gpu",
                filenames=self.video_files, 
                labels=self.labels,         
                sequence_length=num_frames,
                shard_id=0, num_shards=1,
                random_shuffle=False,
                name="Reader"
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
            return videos_jax.reshape(b, t, h * w * c), labels_jax
        except StopIteration:
            return None, None

def evaluate():
    print(f"🚀 Dispositivo JAX activo: {jax.devices()[0]}")

    # --- 1. CONFIGURACIÓN (Coincidente con el nuevo entrenamiento) ---
    DATASET_PATH = "./src/UCF-101"
    CKPT_DIR = os.path.abspath('checkpoints')
    FRAME_SIZE = 64
    SEQ_LEN = 32          # ⬆️ Actualizado
    NUM_CLASSES = 50 
    HIDDEN_DIM = 512      # ⬆️ Actualizado
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3
    EVAL_BATCH_SIZE = 8 

    # --- 2. RECONSTRUCCIÓN DEL SPLIT ---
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
    
    print(f"Total Test Set: {len(test_videos)} videos")

    # --- 3. INICIALIZAR LOADER ---
    test_loader = TestDALILoader(
        video_paths=list(test_videos),
        labels=list(test_labels),
        batch_size=EVAL_BATCH_SIZE,
        num_frames=SEQ_LEN
    )

    # --- 4. CARGAR MODELO ---
    print(f"🧠 Cargando modelo AlphaNet (Hidden: {HIDDEN_DIM})...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    state = create_train_state(jax.random.PRNGKey(0), model, (1, SEQ_LEN, INPUT_DIM))
    
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print("❌ Error: No se encontró ningún checkpoint compatible.")
        return

    # --- 5. BUCLE DE EVALUACIÓN ---
    print("Iniciando inferencia en GPU...")
    all_preds, all_true = [], []

    @jax.jit
    def predict_step(state, batch_x):
        logits, _ = state.apply_fn({'params': state.params}, batch_x)
        return jnp.argmax(logits, axis=-1)

    # Barra de progreso para el test
    pbar = tqdm(total=len(test_videos) // EVAL_BATCH_SIZE, desc="Evaluando")
    while True:
        batch_x, batch_y = test_loader.get_batch()
        if batch_x is None: break
        
        preds = predict_step(state, batch_x)
        all_preds.extend(np.array(preds))
        all_true.extend(np.array(batch_y))
        pbar.update(1)
    pbar.close()

    # --- 6. MÉTRICAS ---
    limit = min(len(all_preds), len(all_true))
    y_pred, y_true = np.array(all_preds)[:limit], np.array(all_true)[:limit]

    print("\n" + "="*40)
    print("📊 RESULTADOS FINALES (AlphaNet 512)")
    print("="*40)
    print(f"Precisión Global: {np.mean(y_pred == y_true) * 100:.2f}%")
    print("\nReporte Detallado:")
    print(classification_report(y_true, y_pred, target_names=target_classes))

if __name__ == "__main__":
    evaluate()