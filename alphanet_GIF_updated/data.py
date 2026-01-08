import os
import glob
import numpy as np
import jax.dlpack
import jax.numpy as jnp

# Importaciones de NVIDIA DALI
from nvidia.dali import pipeline_def, fn, types
from nvidia.dali.plugin.base_iterator import LastBatchPolicy
from nvidia.dali.plugin.jax import DALIGenericIterator

class UCF101DALILoader:
    """
    Cargador de Ultra-Alto Rendimiento usando NVIDIA DALI.
    Decodifica, redimensiona y normaliza videos usando 100% GPU.
    """
    def __init__(self, dataset_dir="./UCF-101", batch_size=4, num_classes=5, frame_size=64, num_frames=16, seed=42):
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.dataset_dir = dataset_dir
        
        # 1. Escaneo de archivos (Igual que antes, para mantener consistencia)
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"El directorio {dataset_dir} no existe.")

        all_classes = sorted([d for d in os.listdir(dataset_dir) 
                              if os.path.isdir(os.path.join(dataset_dir, d))])
        self.classes = all_classes[:num_classes]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.video_files = []
        self.labels = []
        
        print(f"[DALI Loader] Escaneando directorio...")
        for class_name in self.classes:
            class_dir = os.path.join(dataset_dir, class_name)
            videos = sorted(glob.glob(os.path.join(class_dir, "*.avi")))
            for v in videos:
                self.video_files.append(v)
                self.labels.append(self.class_to_idx[class_name])

        total_videos = len(self.video_files)
        print(f"[DALI Loader] Inicializado:")
        print(f"  - Videos totales: {total_videos}")
        print(f"  - Clases: {num_classes}")
        print(f"  - Batch Size: {batch_size}")
        print(f"  - Aceleración: NVIDIA NVDEC (GPU)")

        # 2. Definición del Pipeline de DALI
        # Esto construye el grafo de computación que se ejecutará en la GPU
        @pipeline_def
        def video_pipeline():
            # A. Lectura y Decodificación por Hardware (GPU)
            video, label = fn.readers.video(
                device="gpu",
                filenames=self.video_files,
                labels=self.labels,
                sequence_length=num_frames,
                shard_id=0,
                num_shards=1,
                random_shuffle=True, # Baraja automáticamente cada época
                initial_fill=batch_size * 2,
                seed=seed,
                name="Reader"
            )
            
            # B. Redimensionado (GPU)
            # DALI usa interpolación cúbica por defecto, muy alta calidad
            video = fn.resize(video, size=(frame_size, frame_size))
            
            # C. Normalización y cambio de Layout (GPU)
            # Convertimos de Byte (0-255) a Float (0.0-1.0)
            # Layout actual: F(rames), H, W, C.
            video = fn.crop_mirror_normalize(
                video,
                dtype=types.FLOAT,
                output_layout="FHWC",
                mean=[0.], # Solo queremos escalar, no restar media
                std=[255.] # Dividir por 255
            )
            
            return video, label

        # 3. Construir y montar el Pipeline
        self.pipe = video_pipeline(batch_size=batch_size, num_threads=4, device_id=0)
        self.pipe.build()
        
        # 4. Crear el iterador para JAX
        self.iterator = DALIGenericIterator(
            [self.pipe], 
            ['videos', 'labels'], 
            reader_name="Reader",
            last_batch_policy=LastBatchPolicy.DROP, # <--- CAMBIO CRÍTICO: De PARTIAL a DROP
            auto_reset=True
        )

    def get_batch(self):
        """
        Obtiene el siguiente batch directamente en memoria GPU (JAX Array).
        """
        try:
            # Obtener datos del iterador DALI
            data = next(self.iterator)
            
            # --- FIX: Detección automática de estructura ---
            # A veces DALI devuelve [dict], a veces devuelve dict directo.
            if isinstance(data, list):
                batch_data = data[0]
            else:
                batch_data = data
            
            # Extraer tensores usando las llaves que definimos en output_map
            videos_jax = batch_data['videos'] # Shape: (B, Frames, H, W, C)
            labels_jax = batch_data['labels'] # Shape: (B, 1)
            
            # Aplanar las etiquetas (B, 1) -> (B,)
            labels_jax = labels_jax.reshape(-1)
            
            # --- Flatten de imagen ---
            b, t, h, w, c = videos_jax.shape
            videos_flattened = videos_jax.reshape(b, t, h * w * c)
            
            return videos_flattened, labels_jax
            
        except StopIteration:
            # Fin de la época
            print("Fin de la época alcanzado.")
            return None, None

    def reset(self):
        """
        Reinicia el iterador. DALI lo hace auto, pero esto fuerza el reset
        para sincronizar con tu bucle de épocas en Python.
        """
        self.iterator.reset()

    def __len__(self):
        # Número aproximado de batches por época
        return len(self.video_files) // self.batch_size