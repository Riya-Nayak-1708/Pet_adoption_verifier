
import streamlit as st
import numpy as np
from PIL import Image

from verification import PetListingVerifier
#page confirmation

st.set_page_config(
    page_title="Pet Adoption Verifier",
    page_icon="🐾",
    layout="wide"
)



# LOAD SAVED MODELS


@st.cache_resource
def load_verifier():

    verifier = PetListingVerifier()

    success = verifier.load_model()

    if not success:
        return None

    return verifier



# IMAGE PREPROCESSING

def preprocess_image(uploaded_file):

    image = Image.open(uploaded_file).convert("L")

    # Resize image to 8x8
    image = image.resize((8, 8))

    # Normalize pixel values between 0 and 1
    image_array = np.array(image, dtype=float) / 255.0

    # Convert to Python list
    image_grid = image_array.tolist()

    return image, image_grid



# MAIN APPLICATION

def main():

    st.title("🐾 Pet Adoption Verification System")

    st.write(
        "An AI-powered system to identify potentially "
        "fake pet adoption listings."
    )

    st.divider()

    # Load models
    try:

        verifier = load_verifier()

        if verifier is None:

            st.error(
                "Saved models not found. "
                "Please train models using python -m verification first."
            )

            st.stop()

    except Exception as error:

        st.error(f"Model loading failed: {error}")
        st.stop()

    st.success("CNN, RNN and ANN models loaded successfully!")

    # INPUT SECTION
   

    st.header("Enter Pet Listing Details")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🐶 Pet Image")

        uploaded_file = st.file_uploader(
            "Upload a Cat or Dog image",
            type=["jpg", "jpeg", "png"]
        )

        image_grid = None

        if uploaded_file is not None:

            try:

                display_image, image_grid = preprocess_image(
                    uploaded_file
                )

                st.image(
                    display_image,
                    caption="Uploaded Pet Image",
                    width=250
                )

                st.caption(
                    "Image converted to an 8×8 grayscale grid."
                )

            except Exception as error:

                st.error(f"Image processing failed: {error}")

    with col2:

        st.subheader("📧 Adoption Email")

        email = st.text_area(
            "Paste the adoption email/message",
            placeholder="Enter adoption message here...",
            height=150
        )

    st.divider()

    # ACCOUNT DETAILS

    st.subheader("📋 Account Information")

    col3, col4 = st.columns(2)

    with col3:

        account_age = st.number_input(
            "Account Age (days)",
            min_value=0,
            max_value=100000,
            value=100,
            step=1
        )

    with col4:

        adoption_fee = st.number_input(
            "Adoption Fee (₹)",
            min_value=0,
            max_value=10000000,
            value=2000,
            step=100
        )

    st.divider()

   
    # VERIFICATION

    if st.button(
        "🔍 Verify Adoption Listing",
        use_container_width=True,
        type="primary"
    ):

        if uploaded_file is None:

            st.warning("Please upload a pet image.")

        elif not email.strip():

            st.warning("Please enter the adoption email.")

        elif image_grid is None:

            st.warning("Please upload a valid image.")

        else:

            try:

                with st.spinner("Analyzing adoption listing..."):

                    result = verifier.verify_listing(
                        image=image_grid,
                        email=email,
                        account_age_days=account_age,
                        adoption_fee=adoption_fee
                    )

                st.divider()

                st.header("Verification Results")

                prediction = result["final_prediction"]

                if prediction == "Spam / Fake Listing":

                    st.error(
                        "⚠️ Prediction: Spam / Fake Listing"
                    )

                else:

                    st.success(
                        f"✅ Prediction: {prediction}"
                    )

                # Individual model results
                st.subheader("Individual Model Analysis")

                col5, col6 = st.columns(2)

                with col5:

                    st.metric(
                        "CNN - Dog Probability",
                        f'{result["cnn_dog_probability"]}%'
                    )

                    st.metric(
                        "RNN - Genuine Email Probability",
                        f'{result["rnn_genuine_probability"]}%'
                    )

                # ANN results
                st.subheader("ANN Final Classification")

                for label, probability in result[
                    "class_probabilities"
                ].items():

                    st.write(
                        f"**{label}: {probability}%**"
                    )

                    st.progress(
                        min(1.0, max(0.0, probability / 100))
                    )

                st.info(
                    "This is an experimental prediction based on "
                    "a small synthetic training dataset. "
                    "Please do not treat it as proof that a listing "
                    "or adoption seller is genuine or fraudulent."
                )

            except Exception as error:

                st.error(
                    f"Verification failed: {error}"
                )



# RUN APPLICATION

if __name__ == "__main__":

    main()
