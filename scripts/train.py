import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import pickle

# --- 1. Settings ---
#DATA_TYPE = 'arabic_data' 
DATA_TYPE = 'turkish_data'
DATA_PATH = f'Data/{DATA_TYPE}/'
SAVE_PATH = f'Models/{DATA_TYPE}_model.h5'
CLASS_FILE = f'Models/{DATA_TYPE}_classes.txt'
HISTORY_PATH = f'Models/{DATA_TYPE}_history.pkl'

# --- 2. Data Generators (Separated Training and Validation) ---

# A. Training Data: Full Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2, # We keep this only to tell flow_from_dir the split point
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=False, # Removed flip to preserve sign direction (Crucial for SLR)
    fill_mode='nearest'
)

# B. Validation Data: Rescale ONLY (Scientific Standard)
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# High Batch Size for Faster Training (Since you have 64GB RAM)
BATCH_SIZE = 128 

train_gen = train_datagen.flow_from_directory(
    DATA_PATH, target_size=(64, 64), batch_size=BATCH_SIZE, subset='training', shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATA_PATH, target_size=(64, 64), batch_size=BATCH_SIZE, subset='validation', shuffle=False
)

# --- 3. Advanced Model Architecture ---
model = models.Sequential([
    # Block 1
    layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=regularizers.l2(0.001), input_shape=(64, 64, 3)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),
    
    # Block 2
    layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),
    
    # Block 3
    layers.Conv2D(128, (3,3), padding='same', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D(2,2),

    # Transition to Sequence
    layers.Reshape((8 * 8, 128)), 
    # Optimized LSTM with Dropout (Fast for Windows/CPU)
    layers.LSTM(128, dropout=0.25, return_sequences=False),
    
    # Final Dense Layers
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# --- 4. Loss with Label Smoothing & Callbacks ---
model.compile(
    optimizer='adam', 
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), # Prevents overconfidence
    metrics=['accuracy']
)

# Callbacks
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

# --- 5. Training ---
print(f"--- Starting High-Efficiency Training for: {DATA_TYPE} ---")
history = model.fit(
    train_gen, 
    validation_data=val_gen, 
    epochs=50,
    callbacks=[reduce_lr, early_stop]
)

# --- 6. Saving ---
if not os.path.exists('Models'): os.makedirs('Models')
model.save(SAVE_PATH)

with open(CLASS_FILE, 'w', encoding='utf-8') as f:
    for item in sorted(train_gen.class_indices.keys()):
        f.write("%s\n" % item)

with open(HISTORY_PATH, 'wb') as f:
    pickle.dump(history.history, f)

print(f"--- Final Model Saved Successfully ---")