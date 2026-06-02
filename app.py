from flask import Flask, request, render_template
import os
from preprocess import preprocess_image
from model import load_trained_model

app = Flask(__name__)

# Path to save uploaded images
UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the trained model (you will define this function in model.py)
model = load_trained_model()

@app.route("/", methods=["GET", "POST"])
def upload_image():
    if request.method == "POST":
        # Get the uploaded image
        image_file = request.files["image"]
        if image_file:
            # Save the image
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], image_file.filename)
            image_file.save(image_path)

            # Preprocess the image
            processed_image = preprocess_image(image_path)

            # Make prediction with the model
            prediction = model.predict(processed_image)

            # Convert prediction to readable format
            result = "Face detected!" if prediction > 0.5 else "No face detected."

            # Render the result page
            return render_template("result.html", result=result)

    return render_template("upload.html")

if __name__ == "__main__":
    app.run(debug=True)
