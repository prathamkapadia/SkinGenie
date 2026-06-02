from tensorflow.keras.models import load_model
from preprocess import load_images_from_folder

# Load the model
model = load_model('../models/facial_detection_model.h5')

# Load test data
test_images, test_labels = load_images_from_folder('../data/test')
test_images = test_images / 255.0  # Normalize

# Evaluate the model on test data
loss, accuracy = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {accuracy * 100:.2f}%")
