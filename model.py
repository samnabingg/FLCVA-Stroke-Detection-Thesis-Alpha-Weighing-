# model.py - MEMORY-EFFICIENT VERSION FOR JETSON
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# === CRITICAL: GPU Memory Configuration ===
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Allow memory growth instead of allocating all GPU memory at once
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Optional: Set memory limit (e.g., 1.5GB per process)
        # Uncomment the lines below if you need a hard memory limit
        # tf.config.set_logical_device_configuration(
        #     gpus[0],
        #     [tf.config.LogicalDeviceConfiguration(memory_limit=1536)]
        # )
        print("✓ GPU memory growth enabled")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

# Reduced image size for memory efficiency
IMG_SIZE = 160  # Down from 224 - reduces memory by ~50%
BATCH_SIZE = 8  # Down from 32 - critical for Jetson devices
INITIAL_LR = 0.001

classes = ['NORMAL BRAIN', 'STROKE']

def create_model():
    """
    Lightweight model using MobileNetV2 instead of EfficientNetB3
    MobileNetV2: ~3.5M parameters vs EfficientNetB3: ~12M parameters
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Fine-tune only the last 30 layers (instead of 100)
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        
        # Reduced dense layer size: 256 instead of 512
        layers.Dense(256, activation='relu', 
                    kernel_regularizer=keras.regularizers.l2(0.0005)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Binary classification: 2 classes (Stroke vs Normal)
        layers.Dense(2, activation='softmax')
    ])
    
    # Binary classification: use categorical_crossentropy for 2-class softmax
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss='categorical_crossentropy',
        metrics=['accuracy', 
                keras.metrics.Precision(), 
                keras.metrics.Recall(), 
                keras.metrics.AUC()]
    )
    
    return model

def get_generators(train_dir, valid_dir=None, test_dir=None):
    """
    Reduced augmentation to lower CPU/memory overhead
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,      # Reduced from 35
        width_shift_range=0.2,  # Reduced from 0.3
        height_shift_range=0.2, # Reduced from 0.3
        shear_range=0.15,       # Reduced from 0.25
        zoom_range=0.2,         # Reduced from 0.35
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],  # Reduced range
        fill_mode='nearest'
    )
    
    valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=classes,
        shuffle=True
    )
    
    valid_gen = None if valid_dir is None else valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=classes,
        shuffle=False
    )
    
    test_gen = None if test_dir is None else test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=classes,
        shuffle=False
    )
    
    return train_gen, valid_gen, test_gen