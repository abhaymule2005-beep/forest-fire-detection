import math
import os
import numpy as np
from PIL import Image

from tensorflow.keras import Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess_input
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import to_categorical

"""
This module contains naive transfer learning from VGG16 and InceptionV3 for fire detection.
"""

classes = ['fire', 'no_fire', 'start_fire']
nbr_classes = 3


def generate_from_paths_and_labels(images_paths, labels, batch_size, preprocessing, image_size=(224, 224)):
    number_samples = len(images_paths)

    while True:
        perm = np.random.permutation(number_samples)
        images_paths = images_paths[perm]
        labels = labels[perm]

        for i in range(0, number_samples, batch_size):
            inputs = list(map(
                lambda x: image.load_img(x, target_size=image_size),
                images_paths[i:i + batch_size]
            ))

            inputs = np.array(list(map(
                lambda x: image.img_to_array(x),
                inputs
            )))

            inputs = preprocessing(inputs)
            yield inputs, labels[i:i + batch_size]


def extract_dataset(dataset_path, classes_names, percentage):
    num_classes = len(classes_names)

    images_paths, labels = [], []

    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)
        class_id = classes_names.index(class_name)

        for file in os.listdir(class_path):
            path = os.path.join(class_path, file)

            try:
                Image.open(path).verify()
            except:
                continue

            images_paths.append(path)
            labels.append(class_id)

    labels = to_categorical(labels, num_classes)
    images_paths = np.array(images_paths)

    perm = np.random.permutation(len(images_paths))
    labels = labels[perm]
    images_paths = images_paths[perm]

    border = math.floor(percentage * len(images_paths))

    train_samples, val_samples = images_paths[:border], images_paths[border:]
    train_labels, val_labels = labels[:border], labels[border:]

    print(f"Training on {len(train_samples)} samples")
    print(f"Validation on {len(val_samples)} samples")

    return (train_samples, train_labels), (val_samples, val_labels)


def create_VGG16_based_model():
    base_model = VGG16(include_top=False, weights='imagenet', input_shape=(224, 224, 3))

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(nbr_classes, activation='softmax')(x)

    model = Model(inputs=base_model.inputs, outputs=predictions)

    for layer in model.layers:
        layer.trainable = True

    return model


def train_and_save_VGG16_based_model(dataset_path, percentage=0.9, nbr_epochs=10, batch_size=32):
    model = create_VGG16_based_model()
    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])

    save_dir = "model-saves/VGG16_based/"
    os.makedirs(save_dir, exist_ok=True)

    (train_samples, train_labels), (val_samples, val_labels) = extract_dataset(dataset_path, classes, percentage)

    train_gen = generate_from_paths_and_labels(
        train_samples, train_labels, batch_size, vgg16_preprocess_input
    )

    val_gen = generate_from_paths_and_labels(
        val_samples, val_labels, batch_size, vgg16_preprocess_input
    )

    model.fit(
        train_gen,
        steps_per_epoch=math.ceil(len(train_samples) / batch_size),
        epochs=nbr_epochs,
        validation_data=val_gen,
        validation_steps=math.ceil(len(val_samples) / batch_size),
        verbose=1
    )

    model.save(os.path.join(save_dir, "trained_save.h5"))


def create_Inception_based_model():
    base_model = InceptionV3(include_top=False, weights='imagenet', pooling='max', input_shape=(224, 224, 3))

    x = base_model.output
    x = Dense(512, activation='relu')(x)
    x = Dense(256, activation='relu')(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(nbr_classes, activation='softmax')(x)

    model = Model(inputs=base_model.inputs, outputs=predictions)

    for layer in model.layers:
        layer.trainable = True

    return model


def train_and_save_Inception_based_model(dataset_path, percentage=0.9, nbr_epochs=10, batch_size=32):
    model = create_Inception_based_model()
    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])

    save_dir = "model-saves/Inception_based/"
    os.makedirs(save_dir, exist_ok=True)

    (train_samples, train_labels), (val_samples, val_labels) = extract_dataset(dataset_path, classes, percentage)

    train_gen = generate_from_paths_and_labels(
        train_samples, train_labels, batch_size, inception_preprocess_input
    )

    val_gen = generate_from_paths_and_labels(
        val_samples, val_labels, batch_size, inception_preprocess_input
    )

    model.fit(
        train_gen,
        steps_per_epoch=math.ceil(len(train_samples) / batch_size),
        epochs=nbr_epochs,
        validation_data=val_gen,
        validation_steps=math.ceil(len(val_samples) / batch_size),
        verbose=1
    )

    model.save(os.path.join(save_dir, "best_trained_save.h5"))
if __name__ == "__main__":
    import os

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(BASE_DIR, "dataset")
    model_path = os.path.join(
        BASE_DIR,
        "model-saves",
        "Inception_based",
        "best_trained_save.h5"
    )

    print("Evaluating model from:", model_path)
    print("Using dataset from:", dataset_path)

    (x_val, y_val), _ = extract_dataset(dataset_path, classes, percentage=0.8)

    val_generator = generate_from_paths_and_labels(
        x_val,
        y_val,
        batch_size=8,
        preprocessing=inception_preprocess_input
    )

    model = load_model(model_path)
    loss, acc = model.evaluate(
        val_generator,
        steps=max(1, len(x_val) // 8)
    )

    print("Validation Loss:", loss)
    print("Validation Accuracy:", acc)
