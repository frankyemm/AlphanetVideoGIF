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
from alphanet_GIF_QW.model import QBitSNN
from alphanet_GIF_QW.train import create_train_state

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

# (Mismos imports de antes...)

def evaluate():
    print(f"🚀 Iniciando Evaluación Wave-GIF en: {jax.devices()[0]}")

    # --- CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    CKPT_DIR = os.path.abspath('checkpoints')
    FRAME_SIZE, SEQ_LEN = 64, 32         
    NUM_CLASSES, HIDDEN_DIM = 50, 512
    EVAL_BATCH_SIZE = 16 

    # --- SPLIT TEST 20% ---
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    target_classes = all_classes[:NUM_CLASSES]
    class_to_idx = {cls: idx for idx, cls in enumerate(target_classes)}

    all_videos, all_labels = [], []
    for cls in target_classes:
        vids = sorted(glob.glob(os.path.join(DATASET_PATH, cls, "*.avi")))
        for v in vids:
            all_videos.append(v)
            all_labels.append(class_to_idx[cls])

    data_pairs = list(zip(all_videos, all_labels))
    random.seed(42) 
    random.shuffle(data_pairs)
    split_idx = int(len(data_pairs) * 0.8)
    test_videos, test_labels = zip(*data_pairs[split_idx:])
    
    test_loader = TestDALILoader(test_videos, test_labels, EVAL_BATCH_SIZE, FRAME_SIZE, SEQ_LEN)
    
    # --- MODELO ---
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=NUM_CLASSES, time_steps=SEQ_LEN)
    state = create_train_state(jax.random.PRNGKey(0), model, (1, SEQ_LEN, FRAME_SIZE**2 * 3))
    
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    if state is None:
        print("❌ Error: No se encontró el checkpoint Wave-GIF."); return

    @jax.jit
    def predict_step(state, batch_x):
        # Recogemos también los spikes para ver la eficiencia en test
        logits, spikes = state.apply_fn({'params': state.params}, batch_x)
        return jnp.argmax(logits, axis=-1), jnp.mean(spikes)

    print("⚡ Procesando Inferencia...")
    all_preds, all_true, all_spikes = [], [], []

    while True:
        bx, by = test_loader.get_batch()
        if bx is None: break
        
        preds, avg_s = predict_step(state, bx)
        all_preds.extend(np.array(preds))
        all_true.extend(np.array(by))
        all_spikes.append(avg_s)

    # --- MÉTRICAS ---
    y_pred, y_true = np.array(all_preds), np.array(all_true)
    acc = np.mean(y_pred == y_true)
    avg_s_test = np.mean(all_spikes)

    print("\n" + "="*35)
    print(f"🎯 PRECISIÓN TEST: {acc * 100:.2f}%")
    print(f"🔋 EFICIENCIA (Spikes): {avg_s_test * 100:.1f}%")
    print("="*35)
    
    # Generar archivos
    report = classification_report(y_true, y_pred, target_names=target_classes)
    with open('wave_gif_evaluation.txt', 'w') as f:
        f.write(f"Reporte Wave-GIF\nAcc: {acc*100:.2f}% | Spikes: {avg_s_test*100:.1f}%\n\n{report}")
    
    cm = confusion_matrix(y_true, y_pred)
    np.savetxt('confusion_matrix_wave.csv', cm, delimiter=',', header=",".join(target_classes), comments='')

    print("✅ Resultados guardados en 'wave_gif_evaluation.txt' y 'confusion_matrix_wave.csv'")

if __name__ == "__main__":
    evaluate()