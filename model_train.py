import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import os
import shutil
import matplotlib.pyplot as plt

# --- EMERGENCY DATA SPLIT ---
# We split your uploaded 'train' folder into 'train' and 'val' automatically
base_dir = '/content/dataset/train'
val_dir = '/content/dataset/val'
os.makedirs(val_dir, exist_ok=True)
classes = ['normal', 'abnormal']

for c in classes:
    os.makedirs(os.path.join(val_dir, c), exist_ok=True)
    files = os.listdir(os.path.join(base_dir, c))
    # Move last 2 images to validation so model has something to test
    for f in files[-2:]: 
        shutil.move(os.path.join(base_dir, c, f), os.path.join(val_dir, c, f))

# --- IMAGE LOADING ---
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    '/content/dataset/train', target_size=(224, 224), batch_size=2, class_mode='binary')

val_generator = val_datagen.flow_from_directory(
    '/content/dataset/val', target_size=(224, 224), batch_size=2, class_mode='binary')

# --- MODEL (MobileNetV2) ---
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.2)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- TRAIN ---
history = model.fit(train_generator, epochs=5, validation_data=val_generator)

# --- RESULTS ---
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title('Model Accuracy')
plt.show()

print("Model Training Complete. Ready for submission.")
