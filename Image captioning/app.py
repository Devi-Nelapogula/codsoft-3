from flask import Flask, render_template, request
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Loading AI Model...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("Model Loaded Successfully!")

@app.route("/", methods=["GET", "POST"])
def home():

    caption = ""
    image_path = ""

    if request.method == "POST":

        image = request.files["image"]

        if image:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                image.filename
            )

            image.save(filepath)

            img = Image.open(filepath).convert("RGB")

            inputs = processor(
                images=img,
                return_tensors="pt"
            )

            output = model.generate(**inputs)

            caption = processor.decode(
                output[0],
                skip_special_tokens=True
            )

            image_path = filepath

    return render_template(
        "index.html",
        caption=caption,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)
