import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, GlobalAveragePooling2D,
    Multiply, Lambda, Reshape
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# ---------------- PATH FIX ----------------
# This ensures it always finds the data folder no matter what sub-folder you run from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "data", "fer2013", "train")
VAL_DIR = os.path.join(BASE_DIR, "data", "fer2013", "test")
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.keras")

# ---------------- CONFIG ----------------
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 50           # Will likely stop early around 15-20
NUM_CLASSES = 7

if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
    raise FileNotFoundError(f"Could not find the dataset. Looked in: {TRAIN_DIR}")

# ---------------- DATA LOADERS ----------------
# Added brightness and more augmentation because FER-2013 is small
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2] 
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=False
)

print("✅ CLASS INDEX MAPPING:", train_gen.class_indices)

# ---------------- ATTENTION BLOCK ----------------
def attention_block(x):
    channels = x.shape[-1]
    attn = GlobalAveragePooling2D()(x)
    attn = Dense(channels // 8, activation="relu")(attn)
    attn = Dense(channels, activation="sigmoid")(attn)
    attn = Reshape((1, 1, channels))(attn)
    return Multiply()([x, attn])

# ---------------- MODEL ----------------
gray_input = Input(shape=(IMG_SIZE, IMG_SIZE, 1))

# Convert grayscale to RGB for ResNet
rgb_input = Lambda(
    lambda x: tf.image.grayscale_to_rgb(x),
    output_shape=(IMG_SIZE, IMG_SIZE, 3)
)(gray_input)

base_model = ResNet50V2(
    include_top=False,
    weights="imagenet",
    input_tensor=rgb_input
)

# Freeze the first 140 layers to prevent aggressive overfitting on 48x48 images
for layer in base_model.layers[:140]:
    layer.trainable = False

x = base_model.output
x = attention_block(x)
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(gray_input, output)

# ---------------- COMPILE ----------------
# Reduced learning rate since we are fine-tuning
model.compile(
    optimizer=Adam(learning_rate=5e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- CALLBACKS ----------------
# 1. Early Stopping: Stops automatically if accuracy stops improving for 5 epochs
early_stop = EarlyStopping(
    monitor='val_accuracy', 
    patience=5, 
    restore_best_weights=True,
    verbose=1
)

# 2. Model Checkpoint: Only saves the absolute best version during training
checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ---------------- TRAIN ----------------
print("\n🚀 Starting training... You can hit Ctrl+C to stop early, the best model is auto-saved!")

try:
    history = model.fit(
        train_gen,
        steps_per_epoch=train_gen.samples // BATCH_SIZE,
        validation_data=val_gen,
        validation_steps=val_gen.samples // BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[early_stop, checkpoint]
    )
except KeyboardInterrupt:
    print("\n🛑 Training interrupted by user!")
finally:
    print(f"\n✅ The best model has been saved as {MODEL_PATH}")
