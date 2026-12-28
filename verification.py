
import random
import pickle
from pathlib import Path

from models.ann import (
    load_listing_dataset,
    split_listing_dataset,
    train_cnn,
    train_rnn,
    generate_features,
    ANN,
    evaluate
)

from models.rnn import tokenize


class PetListingVerifier:

    def __init__(self):

        self.cnn = None
        self.rnn = None
        self.ann = None

        self.vocabulary = None
        self.unk_id = None

        self.max_age = 0
        self.max_fee = 0

        self.class_names = [
            "Legit Cat Listing",
            "Legit Dog Listing",
            "Spam / Fake Listing"
        ]

    # ==========================================
    # 1. TRAIN ALL THREE MODELS
    # ==========================================

    def train(self):

        random.seed(42)

        print("\nLoading listing dataset...")

        records = load_listing_dataset()

        training_records, testing_records = split_listing_dataset(
            records
        )

        print(f"Listing dataset loaded: {len(records)}")
        print(f"Training samples: {len(training_records)}")
        print(f"Testing samples: {len(testing_records)}")

        # Calculate normalization values from training data
        self.max_age = max(
            record["age"] for record in training_records
        )

        self.max_fee = max(
            record["fee"] for record in training_records
        )

        # ---------------- CNN ----------------

        print("\n========== TRAINING CNN ==========")

        self.cnn = train_cnn(training_records)

        # ---------------- RNN ----------------

        print("\n========== TRAINING RNN ==========")

        self.rnn, self.vocabulary, self.unk_id = train_rnn()

        # ---------------- ANN FEATURES ----------------

        print("\n========== GENERATING ANN FEATURES ==========")

        # generate_features returns a list of (inputs, label)
        training_data = generate_features(
            training_records,
            self.cnn,
            self.rnn,
            self.vocabulary,
            self.unk_id,
            self.max_age,
            self.max_fee
        )

        testing_data = generate_features(
            testing_records,
            self.cnn,
            self.rnn,
            self.vocabulary,
            self.unk_id,
            self.max_age,
            self.max_fee
        )

        print("Training features generated:", len(training_data))
        print("Testing features generated:", len(testing_data))

        # ---------------- ANN TRAINING ----------------

        print("\n========== TRAINING ANN ==========")

        self.ann = ANN(
            input_size=4,
            hidden_size=8,
            output_size=3,
            learning_rate=0.05
        )

        for epoch in range(500):

            total_loss = 0

            for inputs, target in training_data:

                total_loss += self.ann.train_one(
                    inputs,
                    target
                )

            if (epoch + 1) % 50 == 0:

                average_loss = total_loss / len(training_data)

                print(
                    f"ANN Epoch {epoch + 1}/500 - "
                    f"Loss: {average_loss:.4f}"
                )

        # ---------------- EVALUATION ----------------

        print("\n========== MODEL EVALUATION ==========")

        train_correct, train_accuracy, train_cm = evaluate(
            self.ann,
            training_data
        )

        test_correct, test_accuracy, test_cm = evaluate(
            self.ann,
            testing_data
        )

        print(f"\nTraining accuracy: {train_accuracy:.2f}%")
        print(f"Testing accuracy: {test_accuracy:.2f}%")

        print("\nConfusion Matrix:")

        for name, row in zip(self.class_names, test_cm):

            print(f"{name}: {row}")

        print("\nAll three models are trained and connected.")

        return testing_records

    # ==========================================
    # 2. SAVE TRAINED MODELS
    # ==========================================

    def save_model(self):

        save_dir = (
            Path(__file__).resolve().parent / "saved_models"
        )

        save_dir.mkdir(parents=True, exist_ok=True)

        model_path = save_dir / "pet_verifier.pkl"

        model_data = {
            "cnn": self.cnn,
            "rnn": self.rnn,
            "ann": self.ann,
            "vocabulary": self.vocabulary,
            "unk_id": self.unk_id,
            "max_age": self.max_age,
            "max_fee": self.max_fee,
            "class_names": self.class_names
        }

        with open(model_path, "wb") as file:

            pickle.dump(
                model_data,
                file,
                protocol=pickle.HIGHEST_PROTOCOL
            )

        print("\n========== SAVING MODELS ==========")

        print("CNN, RNN and ANN saved successfully.")
        print("Saved location:", model_path)

    # ==========================================
    # 3. LOAD SAVED MODELS
    # ==========================================

    def load_model(self):

        model_path = (
            Path(__file__).resolve().parent
            / "saved_models"
            / "pet_verifier.pkl"
        )

        if not model_path.exists():

            return False

        with open(model_path, "rb") as file:

            model_data = pickle.load(file)

        self.cnn = model_data["cnn"]
        self.rnn = model_data["rnn"]
        self.ann = model_data["ann"]

        self.vocabulary = model_data["vocabulary"]
        self.unk_id = model_data["unk_id"]

        self.max_age = model_data["max_age"]
        self.max_fee = model_data["max_fee"]

        self.class_names = model_data["class_names"]

        print("\n========== LOADING SAVED MODELS ==========")

        print("CNN loaded successfully.")
        print("RNN loaded successfully.")
        print("ANN loaded successfully.")
        print("Vocabulary loaded successfully.")

        print("\nAll models loaded successfully.")

        return True

    # ==========================================
    # 4. VERIFY PET ADOPTION LISTING
    # ==========================================

    def verify_listing(
        self,
        image,
        email,
        account_age_days,
        adoption_fee
    ):

        if self.ann is None:

            raise RuntimeError(
                "Models are not loaded. Train or load models first."
            )

        # Validate image dimensions
        if len(image) != 8 or any(len(row) != 8 for row in image):

            raise ValueError(
                "Image must be an 8x8 grid."
            )

        # Validate metadata
        if account_age_days < 0 or adoption_fee < 0:

            raise ValueError(
                "Account age and adoption fee cannot be negative."
            )

        # ---------------- CNN PREDICTION ----------------

        cnn_prediction, _, _ = self.cnn.forward(image)

        cnn_dog_probability = cnn_prediction * 100

        # ---------------- RNN PREDICTION ----------------

        words = tokenize(email)

        sequence = [
            self.vocabulary.get(word, self.unk_id)
            for word in words
        ]

        rnn_probability = self.rnn.predict_probability(
            sequence
        )

        rnn_genuine_probability = rnn_probability * 100

        # ---------------- NORMALIZATION ----------------

        normalized_age = (
            account_age_days / self.max_age
            if self.max_age > 0 else 0
        )

        normalized_fee = (
            adoption_fee / self.max_fee
            if self.max_fee > 0 else 0
        )

        # ---------------- ANN INPUT ----------------

        inputs = [
            cnn_prediction,
            rnn_probability,
            normalized_age,
            normalized_fee
        ]

        # ---------------- FINAL PREDICTION ----------------

        probabilities = self.ann.predict_probability(inputs)

        predicted_class = probabilities.index(
            max(probabilities)
        )

        result = {

            "final_prediction": self.class_names[predicted_class],

            "class_probabilities": {
                self.class_names[i]: round(
                    probabilities[i] * 100, 2
                )
                for i in range(len(self.class_names))
            },

            "cnn_dog_probability": round(
                cnn_dog_probability, 2
            ),

            "rnn_genuine_probability": round(
                rnn_genuine_probability, 2
            )
        }

        return result


# ==============================================
# 5. MAIN FUNCTION
# ==============================================

def main():

    verifier = PetListingVerifier()

    # First try loading saved models
    if verifier.load_model():

        print("\nSkipping training.")
        print("Using previously saved models.")

    else:

        print("\nNo saved models found.")
        print("Starting model training...")

        verifier.train()

        # Save trained models
        verifier.save_model()

    # Load one sample listing
    records = load_listing_dataset()

    sample = records[0]

    print("\n========== END-TO-END SAMPLE VERIFICATION ==========")

    result = verifier.verify_listing(
        image=sample["image"],
        email=sample["email"],
        account_age_days=sample["age"],
        adoption_fee=sample["fee"]
    )

    print("\nFinal prediction:", result["final_prediction"])

    print(
        "CNN Dog probability:",
        result["cnn_dog_probability"],
        "%"
    )

    print(
        "RNN Genuine probability:",
        result["rnn_genuine_probability"],
        "%"
    )

    print("\nANN Class Probabilities:")

    for label, probability in result["class_probabilities"].items():

        print(f"{label}: {probability}%")

    print("\nVerification completed successfully.")


if __name__ == "__main__":

    main()
