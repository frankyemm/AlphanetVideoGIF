import os
import sys

# --- FIX PARA CUDNN (Igual que en main_run.py) ---
try:
    import nvidia.cudnn
    os.environ['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', '') + ':' + os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib')
except ImportError:
    pass

# --- CONFIGURACIÓN DE MEMORIA ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.60" 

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

from alphanet.model import QBitSNN
from alphanet.train import create_train_state

# --- CLASE ESPECIAL: LOADER PARA TEST ---
class TestDALILoader:
    def __init__(self, video_paths, labels, batch_size=8, frame_size=64, num_frames=16):
        """
        Loader DALI específico para evaluación.
        """
        self.batch_size = batch_size
        self.video_files = video_paths # Corregido nombre variable interna
        self.labels = labels
        self.num_frames = num_frames
        
        print(f"[TestLoader] Cargando {len(video_paths)} videos específicos en GPU...")

        @pipeline_def
        def eval_pipeline():
            # A. Lectura de archivos ESPECÍFICOS (GPU)
            video, label = fn.readers.video(
                device="gpu",
                filenames=self.video_files, 
                labels=self.labels,         
                sequence_length=num_frames,
                shard_id=0,
                num_shards=1,
                random_shuffle=False,       # NO barajar en test
                initial_fill=batch_size * 2,
                name="Reader"
            )
            
            # B. Preprocesamiento
            video = fn.resize(video, size=(frame_size, frame_size))
            video = fn.crop_mirror_normalize(
                video,
                dtype=types.FLOAT,
                output_layout="FHWC",
                mean=[0.], std=[255.]
            )
            return video, label

        self.pipe = eval_pipeline(batch_size=batch_size, num_threads=2, device_id=0)
        self.pipe.build()
        
        # Usamos DROP para evitar problemas de batch incompleto en JAX
        self.iterator = DALIGenericIterator(
            [self.pipe], ['videos', 'labels'], reader_name="Reader",
            last_batch_policy=LastBatchPolicy.DROP 
        )

    def get_batch(self):
        try:
            data = next(self.iterator)
            
            # --- FIX CRÍTICO: Detección de estructura ---
            if isinstance(data, list):
                batch_data = data[0]
            else:
                batch_data = data
            
            videos_jax = batch_data['videos']
            labels_jax = batch_data['labels'].reshape(-1)
            
            # Flatten: (B, T, H, W, C) -> (B, T, Features)
            b, t, h, w, c = videos_jax.shape
            videos_flattened = videos_jax.reshape(b, t, h * w * c)
            
            return videos_flattened, labels_jax
        except StopIteration:
            return None, None

def evaluate():
    print(f"Dispositivo JAX activo: {jax.devices()[0]}")

    # --- 1. CONFIGURACIÓN ---
    DATASET_PATH = "./src/UCF-101"
    CKPT_DIR = os.path.abspath('checkpoints')
    FRAME_SIZE = 64
    SEQ_LEN = 16
    NUM_CLASSES = 50 
    HIDDEN_DIM = 512
    INPUT_DIM = FRAME_SIZE * FRAME_SIZE * 3
    OUTPUT_DIM = NUM_CLASSES
    EVAL_BATCH_SIZE = 8 

    # --- 2. RECONSTRUCCIÓN MANUAL DEL SPLIT (CPU) ---
    print("Escaneando archivos para generar split 80/20...")
    if not os.path.exists(DATASET_PATH):
        print("Error: Directorio no encontrado")
        return

    all_classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    target_classes = all_classes[:NUM_CLASSES]
    class_to_idx = {cls: idx for idx, cls in enumerate(target_classes)}

    all_videos = []
    all_labels = []

    for class_name in target_classes:
        class_dir = os.path.join(DATASET_PATH, class_name)
        videos = sorted(glob.glob(os.path.join(class_dir, "*.avi")))
        for v in videos:
            all_videos.append(v)
            all_labels.append(class_to_idx[class_name])

    # Barajamos IGUAL que en el entrenamiento
    data_pairs = list(zip(all_videos, all_labels))
    random.seed(42) # <--- IMPORTANTE: Misma semilla
    random.shuffle(data_pairs)
    
    v_shuffled, l_shuffled = zip(*data_pairs)
    split_idx = int(len(v_shuffled) * 0.8)
    
    # Nos quedamos solo con el 20% final (Test Set)
    test_videos = list(v_shuffled[split_idx:])
    test_labels = list(l_shuffled[split_idx:])
    
    print(f"Total Test Set: {len(test_videos)} videos")

    # --- 3. INICIALIZAR LOADER DALI ---
    test_loader = TestDALILoader(
        video_paths=test_videos,
        labels=test_labels,
        batch_size=EVAL_BATCH_SIZE,
        frame_size=FRAME_SIZE,
        num_frames=SEQ_LEN
    )

    # --- 4. CARGAR MODELO ---
    print("Cargando modelo...")
    model = QBitSNN(hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM, time_steps=SEQ_LEN)
    rng = jax.random.PRNGKey(0)
    dummy_x = jnp.ones((1, SEQ_LEN, INPUT_DIM))
    state = create_train_state(rng, model, dummy_x.shape)
    
    # Cargar Checkpoint
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=state)
    
    # --- 5. BUCLE DE EVALUACIÓN ---
    print("Iniciando inferencia en GPU...")
    all_preds = []
    all_true = []

    @jax.jit
    def predict_step(state, batch_x):
        logits, _ = state.apply_fn({'params': state.params}, batch_x)
        return jnp.argmax(logits, axis=-1)

    while True:
        batch_x, batch_y = test_loader.get_batch()
        if batch_x is None:
            break
            
        preds = predict_step(state, batch_x)
        
        all_preds.extend(np.array(preds))
        all_true.extend(np.array(batch_y))

    # --- 6. MÉTRICAS ---
    # Ajustamos longitudes por si el último batch se cortó
    limit = min(len(all_preds), len(all_true))
    y_pred = np.array(all_preds)[:limit]
    y_true = np.array(all_true)[:limit]

    print("\n" + "="*30)
    print("RESULTADOS FINALES (GPU DALI)")
    print("="*30)
    
    acc = np.mean(y_pred == y_true)
    print(f"Precisión Global: {acc * 100:.2f}%")
    
    # Calcular matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    print("\nMatriz de Confusión:")
    print(cm)
    
    # Calcular reporte de clasificación
    report = classification_report(y_true, y_pred, target_names=target_classes)
    print("\nReporte Detallado:")
    print(report)

    # --- 7. GUARDAR RESULTADOS EN ARCHIVOS ---
    # Guardar todo en un archivo de texto
    with open('evaluation_results.txt', 'w') as f:
        f.write("RESULTADOS FINALES (GPU DALI)\n")
        f.write("="*30 + "\n")
        f.write(f"Precisión Global: {acc * 100:.2f}%\n\n")
        f.write("Matriz de Confusión:\n")
        f.write(np.array2string(cm, separator=', '))
        f.write("\n\n")
        f.write("Reporte Detallado:\n")
        f.write(report)
    
    # Guardar matriz de confusión en un archivo .csv
    np.savetxt('confusion_matrix.csv', cm, delimiter=',', fmt='%d')
    
    print("\nResultados guardados en:")
    print(" - evaluation_results.txt")
    print(" - confusion_matrix.csv")

if __name__ == "__main__":
    evaluate()