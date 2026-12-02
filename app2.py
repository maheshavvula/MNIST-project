
import streamlit as st
import numpy as np
import joblib

from PIL import Image, ImageOps


# --------------------------------
# 1. Load the trained model
# --------------------------------

model = joblib.load("mnist_digit_model.pkl")


# --------------------------------
# 2. Streamlit page configuration
# --------------------------------

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢",
    layout="centered"
)


# --------------------------------
# 3. Application title
# --------------------------------

st.title("🔢 Handwritten Digit Recognition")

st.write(
    "Upload a handwritten digit image "
    "to predict the digit from 0 to 9."
)


# --------------------------------
# 4. Image preprocessing function
# --------------------------------

def preprocess_image(image):

    # Convert image into grayscale
    image = ImageOps.grayscale(image)

    # Resize image to 28 x 28
    image = image.resize(
        (28, 28),
        Image.Resampling.LANCZOS
    )

    # Convert image into NumPy array
    image_array = np.array(image)

    # Check background using corner pixels
    corners = [
        image_array[0, 0],
        image_array[0, -1],
        image_array[-1, 0],
        image_array[-1, -1]
    ]

    # Invert if background is white
    if np.mean(corners) > 127:
        image_array = 255 - image_array

    # Normalize pixel values (0 to 1)
    normalized_image = (
        image_array.astype(np.float32) / 255.0
    )

    # Flatten image into 784 features
    flattened_image = normalized_image.reshape(1, 784)

    return normalized_image, flattened_image


# --------------------------------
# 5. Upload handwritten image
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)


# --------------------------------
# 6. Display and predict
# --------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Original Image")

    st.image(image, width=250)

    # Apply preprocessing
    processed_image, flattened_image = preprocess_image(image)

    st.subheader("Processed Image (28 x 28)")

    st.image(
        processed_image,
        width=250,
        clamp=True
    )

    st.write("Image Shape:", flattened_image.shape)

    # Prediction button
    if st.button("Predict Digit"):

        prediction = model.predict(flattened_image)

        st.success(
            f"Predicted Digit: {prediction[0]}"
        )

        # Display prediction confidence
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                flattened_image
            )

            confidence = np.max(probabilities) * 100

            st.write(
                f"Prediction Confidence: {confidence:.2f}%"
            )
