
import csv
import random
import math

from models.cnn import CNN
from models.rnn import (
    RNN,
    tokenize,
    load_dataset as load_email_dataset,
    split_dataset as split_email_dataset,
    build_vocabulary,
    convert_to_sequences
)

# 1. LOAD LISTING DATASET

def load_listing_dataset():

    records = []

    with open("data/dataset.csv", "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            pixels = [
                float(value)
                for value in row["image_grid"].split(",")
            ]

            image = [
                pixels[i:i + 8]
                for i in range(0, 64, 8)
            ]

            age = float(row["account_age_days"])
            fee = float(row["adoption_fee"])

            if row["label"] == "Legit Cat Listing":
                label = 0

            elif row["label"] == "Legit Dog Listing":
                label = 1

            else:
                label = 2

            records.append({
                "image": image,
                "email": row["email_text"],
                "age": age,
                "fee": fee,
                "label": label,
                "cnn_label": 1 if row["image_label"] == "Dog" else 0
            })

    return records


# 2. SPLIT LISTING DATASET FIRST


def split_listing_dataset(records):

    class_data = {
        0: [],
        1: [],
        2: []
    }

    for record in records:
        class_data[record["label"]].append(record)

    training_records = []
    testing_records = []

    for label in class_data:

        samples = class_data[label][:]
        random.shuffle(samples)

        split = int(len(samples) * 0.8)

        training_records.extend(samples[:split])
        testing_records.extend(samples[split:])

    random.shuffle(training_records)
    random.shuffle(testing_records)

    return training_records, testing_records

# 3. TRAIN CNN ON TRAINING IMAGES ONLY

def train_cnn(records):

    model = CNN(
        num_filters=4,
        learning_rate=0.01
    )

    print("\nTraining CNN using training images only...")

    for epoch in range(300):

        total_loss = 0

        shuffled_records = records[:]
        random.shuffle(shuffled_records)

        for record in shuffled_records:

            total_loss += model.train_one(
                record["image"],
                record["cnn_label"]
            )

        if (epoch + 1) % 50 == 0:

            print(
                f"CNN Epoch {epoch + 1}/300 "
                f"- Loss: {total_loss / len(records):.4f}"
            )

    return model



# 4. TRAIN RNN MODEL

def train_rnn():

    print("\nLoading email dataset...")

    email_records = load_email_dataset()

    training_data, testing_data, _, _ = split_email_dataset(
        email_records
    )

    vocabulary, unk_id = build_vocabulary(training_data)

    train_sequences = convert_to_sequences(
        training_data,
        vocabulary,
        unk_id
    )

    model = RNN(
        vocab_size=len(vocabulary),
        hidden_size=16,
        learning_rate=0.02
    )

    print("\nTraining RNN for feature extraction...")

    for epoch in range(300):

        random.shuffle(train_sequences)

        total_loss = 0

        for sequence, label in train_sequences:

            loss = model.train_one(sequence, label)
            total_loss += loss

        if (epoch + 1) % 50 == 0:

            print(
                f"RNN Epoch {epoch + 1}/300 "
                f"- Loss: {total_loss / len(train_sequences):.4f}"
            )

    return model, vocabulary, unk_id

# 5. ANN CLASS


class ANN:

    def __init__(
        self,
        input_size=4,
        hidden_size=8,
        output_size=3,
        learning_rate=0.05
    ):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.learning_rate = learning_rate

        self.W1 = [
            [
                random.uniform(-0.5, 0.5)
                for _ in range(input_size)
            ]
            for _ in range(hidden_size)
        ]

        self.b1 = [0.0 for _ in range(hidden_size)]

        self.W2 = [
            [
                random.uniform(-0.5, 0.5)
                for _ in range(hidden_size)
            ]
            for _ in range(output_size)
        ]

        self.b2 = [0.0 for _ in range(output_size)]

    # Softmax activation

    def softmax(self, values):

        maximum = max(values)

        exponents = [
            math.exp(value - maximum)
            for value in values
        ]

        total = sum(exponents)

        return [
            value / total
            for value in exponents
        ]

    # Forward propagation

    def forward(self, inputs):

        hidden = []

        for i in range(self.hidden_size):

            value = self.b1[i]

            for j in range(self.input_size):
                value += self.W1[i][j] * inputs[j]

            hidden.append(math.tanh(value))

        outputs = []

        for i in range(self.output_size):

            value = self.b2[i]

            for j in range(self.hidden_size):
                value += self.W2[i][j] * hidden[j]

            outputs.append(value)

        probabilities = self.softmax(outputs)

        return probabilities, hidden

    # Backpropagation

    def train_one(self, inputs, target):

        probabilities, hidden = self.forward(inputs)

        epsilon = 1e-10

        loss = -math.log(
            probabilities[target] + epsilon
        )

        output_gradients = probabilities[:]
        output_gradients[target] -= 1

        hidden_gradients = [0.0] * self.hidden_size

        for j in range(self.hidden_size):

            for i in range(self.output_size):

                hidden_gradients[j] += (
                    self.W2[i][j] * output_gradients[i]
                )

            hidden_gradients[j] *= (
                1 - hidden[j] ** 2
            )

        # Update output weights

        for i in range(self.output_size):

            for j in range(self.hidden_size):

                gradient = (
                    output_gradients[i] * hidden[j]
                )

                self.W2[i][j] -= (
                    self.learning_rate * gradient
                )

            self.b2[i] -= (
                self.learning_rate * output_gradients[i]
            )

        # Update input weights

        for i in range(self.hidden_size):

            for j in range(self.input_size):

                gradient = (
                    hidden_gradients[i] * inputs[j]
                )

                self.W1[i][j] -= (
                    self.learning_rate * gradient
                )

            self.b1[i] -= (
                self.learning_rate * hidden_gradients[i]
            )

        return loss

    # Prediction

    def predict_probability(self, inputs):

        probabilities, _ = self.forward(inputs)

        return probabilities

    def predict(self, inputs):

        probabilities = self.predict_probability(inputs)

        return probabilities.index(max(probabilities))



# 6. GENERATE ANN FEATURES
# ==========================================

def generate_features(
    records,
    cnn,
    rnn,
    vocabulary,
    unk_id,
    max_age,
    max_fee
):

    features = []

    for record in records:

        # CNN prediction probability (Dog)

        cnn_probability, _, _ = cnn.forward(
            record["image"]
        )

        # RNN prediction probability (Genuine)

        words = tokenize(record["email"])

        sequence = [
            vocabulary.get(word, unk_id)
            for word in words
        ]

        rnn_probability = rnn.predict_probability(
            sequence
        )

        # Normalize metadata using training-set maximums

        account_age = (
            record["age"] / max_age if max_age else 0
        )

        adoption_fee = (
            record["fee"] / max_fee if max_fee else 0
        )

        inputs = [
            cnn_probability,
            rnn_probability,
            account_age,
            adoption_fee
        ]

        features.append((
            inputs,
            record["label"]
        ))

    return features



# 7. EVALUATION
def evaluate(model, data):

    correct = 0

    confusion_matrix = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ]

    for inputs, actual in data:

        predicted = model.predict(inputs)

        if predicted == actual:
            correct += 1

        confusion_matrix[actual][predicted] += 1

    accuracy = (
        correct / len(data) * 100
        if data else 0
    )

    return correct, accuracy, confusion_matrix


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    random.seed(42)

    # Load listing dataset

    records = load_listing_dataset()

    print("Listing dataset loaded:", len(records))

    print(
        "Cat listings:",
        sum(1 for r in records if r["label"] == 0)
    )

    print(
        "Dog listings:",
        sum(1 for r in records if r["label"] == 1)
    )

    print(
        "Spam listings:",
        sum(1 for r in records if r["label"] == 2)
    )

    # Split BEFORE training CNN

    training_records, testing_records = split_listing_dataset(
        records
    )

    print("\nListing training samples:", len(training_records))
    print("Listing testing samples:", len(testing_records))

    # Calculate normalization values from training data only

    max_age = max(r["age"] for r in training_records)
    max_fee = max(r["fee"] for r in training_records)

    # Train CNN only on training images

    cnn = train_cnn(training_records)

    # Train RNN

    rnn, vocabulary, unk_id = train_rnn()

    # Generate training features

    print("\nGenerating ANN training features...")

    training_data = generate_features(
        training_records,
        cnn,
        rnn,
        vocabulary,
        unk_id,
        max_age,
        max_fee
    )

    # Generate testing features separately

    print("\nGenerating ANN testing features...")

    testing_data = generate_features(
        testing_records,
        cnn,
        rnn,
        vocabulary,
        unk_id,
        max_age,
        max_fee
    )

    print("\nTraining samples:", len(training_data))
    print("Testing samples:", len(testing_data))

    # Create ANN

    model = ANN(
        input_size=4,
        hidden_size=8,
        output_size=3,
        learning_rate=0.05
    )

    # Train ANN

    print("\nStarting ANN Training...\n")

    epochs = 500

    for epoch in range(epochs):

        random.shuffle(training_data)

        total_loss = 0

        for inputs, label in training_data:

            loss = model.train_one(inputs, label)

            total_loss += loss

        average_loss = (
            total_loss / len(training_data)
        )

        if (epoch + 1) % 50 == 0:

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.4f}"
            )

    print("\nANN Training Completed!")

    # Evaluate model

    train_results = evaluate(model, training_data)
    test_results = evaluate(model, testing_data)

    print("\nTRAINING RESULTS")

    print("Correct predictions:", train_results[0])
    print(f"Training accuracy: {train_results[1]:.2f}%")

    print("\nTESTING RESULTS")

    print("Correct predictions:", test_results[0])
    print("Total testing samples:", len(testing_data))

    print(f"Testing accuracy: {test_results[1]:.2f}%")

    # Confusion matrix

    print("\nCONFUSION MATRIX")

    print("Actual / Predicted")
    print("Cat  :", test_results[2][0])
    print("Dog  :", test_results[2][1])
    print("Spam :", test_results[2][2])

    # Sample predictions

    print("\nSAMPLE ANN PREDICTIONS")

    class_names = [
        "Legit Cat Listing",
        "Legit Dog Listing",
        "Spam / Fake Listing"
    ]

    for inputs, actual in testing_data[:5]:

        prediction = model.predict(inputs)

        probabilities = model.predict_probability(inputs)

        print("\nPrediction:", class_names[prediction])
        print("Actual:", class_names[actual])

        print(
            "Probabilities:",
            [round(p * 100, 2) for p in probabilities]
        )


if __name__ == "__main__":
    main()
