import math
import os
import cv2
import numpy as np
from matplotlib import pyplot as plt

# ✅ FIX: use tensorflow.keras everywhere
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input

from setup.naive_approach import extract_dataset, generate_from_paths_and_labels

# classes
classes = ['fire', 'no_fire', 'start_fire']


# ----------------------------------------------------------
# GRAPHICAL EVALUATION
# ----------------------------------------------------------
def graphically_evaluate_model(model_path, classes_names, test_image_dir, preprocess_input, image_size=(224, 224)):

    model = load_model(model_path)

    for test_image_path in os.listdir(test_image_dir):

        img = image.load_img(os.path.join(test_image_dir, test_image_path), target_size=image_size)

        processed_img = image.img_to_array(img)
        processed_img = np.expand_dims(processed_img, axis=0)
        processed_img = preprocess_input(processed_img)

        predictions = model.predict(processed_img)[0]

        result = [(classes_names[i], float(predictions[i]) * 100.0) for i in range(len(classes_names))]
        result.sort(reverse=True, key=lambda x: x[1])

        img = cv2.imread(os.path.join(test_image_dir, test_image_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        font = cv2.FONT_HERSHEY_SIMPLEX

        top_class, top_prob = result[0]
        text = f"{top_class} : {top_prob:.2f}%"

        cv2.putText(img, text, (20, 40), font, 1, (255, 255, 255), 2)

        print("\nPredictions:")
        for c, p in result:
            print(f"{c}: {p:.2f}%")

        plt.imshow(img)
        plt.title(text)
        plt.axis("off")
        plt.show()


# ----------------------------------------------------------
# MODEL EVALUATION
# ----------------------------------------------------------
def evaluate_model(model_path, classes, preprocessing, dataset_path):

    (train_samples, train_labels), (val_samples, val_labels) = extract_dataset(dataset_path, classes, 0.8)

    batch_size = 4

    val_gen = generate_from_paths_and_labels(
        val_samples,
        val_labels,
        batch_size,
        preprocessing,
        image_size=(224, 224)
    )

    model = load_model(model_path)

    steps = max(1, len(val_samples) // batch_size)

    loss, acc = model.evaluate(val_gen, steps=steps, verbose=1)

    print("\n✅ Evaluation Results")
    print("Loss:", loss)
    print("Accuracy:", acc)

    return loss, acc


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    dataset_path = os.path.join(BASE_DIR, "dataset")
    model_path = os.path.join(BASE_DIR, "final_fire_model.h5")

    print("Dataset:", dataset_path)
    print("Model:", model_path)

    # safety check
    if not os.path.exists(dataset_path):
        print("❌ Dataset folder not found!")
        exit()

    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        exit()

    evaluate_model(
        model_path=model_path,
        classes=classes,
        preprocessing=preprocess_input,
        dataset_path=dataset_path
    )