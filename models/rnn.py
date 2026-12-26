
import csv
import re
import random
import math


# 1. TEXT TOKENIZATION

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


# 2. RNN MODEL

class RNN:

    def __init__(self, vocab_size, hidden_size=16, learning_rate=0.02):

        self.hidden_size = hidden_size
        self.learning_rate = learning_rate

        # Word embeddings
        self.embeddings = [
            [random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
            for _ in range(vocab_size)
        ]

        # Recurrent weights
        self.W_hh = [
            [random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
            for _ in range(hidden_size)
        ]

        self.b_h = [0.0 for _ in range(hidden_size)]

        # Output layer
        self.W_y = [
            random.uniform(-0.1, 0.1)
            for _ in range(hidden_size)
        ]

        self.b_y = 0.0

    def sigmoid(self, x):
        x = max(-50, min(50, x))
        return 1 / (1 + math.exp(-x))

    # FORWARD PROPAGATION

    def forward(self, sequence):

        h = [0.0 for _ in range(self.hidden_size)]
        hidden_states = [h]

        for word_id in sequence:

            previous_h = h
            new_h = []

            for i in range(self.hidden_size):

                value = self.embeddings[word_id][i] + self.b_h[i]

                for j in range(self.hidden_size):
                    value += self.W_hh[i][j] * previous_h[j]

                new_h.append(math.tanh(value))

            h = new_h
            hidden_states.append(h)

        output = self.b_y

        for i in range(self.hidden_size):
            output += self.W_y[i] * h[i]

        prediction = self.sigmoid(output)

        return prediction, hidden_states

    # TRAINING WITH BPTT

    def train_one(self, sequence, target):

        prediction, hidden_states = self.forward(sequence)

        epsilon = 1e-10

        loss = -(
            target * math.log(prediction + epsilon)
            + (1 - target) * math.log(1 - prediction + epsilon)
        )

        output_delta = prediction - target

        # Output layer gradients
        grad_W_y = [
            output_delta * hidden_states[-1][i]
            for i in range(self.hidden_size)
        ]

        grad_b_y = output_delta

        # Initialize gradients
        grad_embeddings = [
            [0.0 for _ in range(self.hidden_size)]
            for _ in range(len(self.embeddings))
        ]

        grad_W_hh = [
            [0.0 for _ in range(self.hidden_size)]
            for _ in range(self.hidden_size)
        ]

        grad_b_h = [0.0 for _ in range(self.hidden_size)]

        # Backpropagation Through Time
        dh_next = [0.0 for _ in range(self.hidden_size)]

        for t in range(len(sequence) - 1, -1, -1):

            current_h = hidden_states[t + 1]
            previous_h = hidden_states[t]

            dh = []

            for i in range(self.hidden_size):

                if t == len(sequence) - 1:
                    output_gradient = self.W_y[i] * output_delta
                else:
                    output_gradient = 0.0

                total_gradient = output_gradient + dh_next[i]

                dh.append(
                    total_gradient * (1 - current_h[i] ** 2)
                )

            dh_previous = [0.0 for _ in range(self.hidden_size)]

            for i in range(self.hidden_size):

                grad_b_h[i] += dh[i]

                grad_embeddings[sequence[t]][i] += dh[i]

                for j in range(self.hidden_size):

                    grad_W_hh[i][j] += dh[i] * previous_h[j]

                    dh_previous[j] += self.W_hh[i][j] * dh[i]

            dh_next = dh_previous

        # Gradient clipping
        all_gradients = (
            grad_W_y
            + [grad_b_y]
            + grad_b_h
            + [v for row in grad_W_hh for v in row]
            + [v for row in grad_embeddings for v in row]
        )

        max_gradient = max(
            [abs(v) for v in all_gradients] + [1.0]
        )

        scale = 5.0 / max_gradient if max_gradient > 5.0 else 1.0

        # Update output layer
        for i in range(self.hidden_size):
            self.W_y[i] -= (
                self.learning_rate * grad_W_y[i] * scale
            )

        self.b_y -= self.learning_rate * grad_b_y * scale

        # Update recurrent layer
        for i in range(self.hidden_size):

            self.b_h[i] -= (
                self.learning_rate * grad_b_h[i] * scale
            )

            for j in range(self.hidden_size):

                self.W_hh[i][j] -= (
                    self.learning_rate * grad_W_hh[i][j] * scale
                )

        # Update embeddings
        for word_id in range(len(self.embeddings)):

            for i in range(self.hidden_size):

                self.embeddings[word_id][i] -= (
                    self.learning_rate
                    * grad_embeddings[word_id][i]
                    * scale
                )

        return loss

    # PREDICTION

    def predict_probability(self, sequence):
        prediction, _ = self.forward(sequence)
        return prediction

    def predict(self, sequence):

        probability = self.predict_probability(sequence)

        if probability >= 0.5:
            return "Genuine"

        return "Spam"


# 3. LOAD EMAIL DATASET

def load_dataset():

    records = []

    with open(
        "data/email_dataset.csv",
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            words = tokenize(row["email_text"])

            label = (
                1 if row["email_label"] == "Genuine" else 0
            )

            template_id = row["template_id"]

            records.append((words, label, template_id))

    return records


# 4. TEMPLATE-BASED DATASET SPLIT

def split_dataset(records):

    genuine_templates = list(set(
        template_id
        for words, label, template_id in records
        if label == 1
    ))

    spam_templates = list(set(
        template_id
        for words, label, template_id in records
        if label == 0
    ))

    random.shuffle(genuine_templates)
    random.shuffle(spam_templates)

    # 16 templates for training
    # 4 templates for testing

    train_template_ids = set(
        genuine_templates[:16] + spam_templates[:16]
    )

    test_template_ids = set(
        genuine_templates[16:] + spam_templates[16:]
    )

    training_data = [
        record for record in records
        if record[2] in train_template_ids
    ]

    testing_data = [
        record for record in records
        if record[2] in test_template_ids
    ]

    random.shuffle(training_data)
    random.shuffle(testing_data)

    return (
        training_data,
        testing_data,
        train_template_ids,
        test_template_ids
    )


# 5. BUILD VOCABULARY

def build_vocabulary(training_data):

    vocabulary = {}

    for words, _, _ in training_data:

        for word in words:

            if word not in vocabulary:
                vocabulary[word] = len(vocabulary)

    # Special token for unseen words
    unk_id = len(vocabulary)
    vocabulary["<UNK>"] = unk_id

    return vocabulary, unk_id


# 6. CONVERT WORDS TO NUMBERS

def convert_to_sequences(data, vocabulary, unk_id):

    sequences = []

    for words, label, template_id in data:

        sequence = [
            vocabulary.get(word, unk_id)
            for word in words
        ]

        sequences.append((sequence, label))

    return sequences


# 7. EVALUATION METRICS

def evaluate(model, data):

    correct = 0

    # Spam is treated as the positive class
    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    for sequence, actual_label in data:

        prediction = model.predict(sequence)

        predicted_label = (
            1 if prediction == "Genuine" else 0
        )

        if predicted_label == actual_label:
            correct += 1

        if actual_label == 0 and predicted_label == 0:
            true_positive += 1

        elif actual_label == 1 and predicted_label == 0:
            false_positive += 1

        elif actual_label == 0 and predicted_label == 1:
            false_negative += 1

        else:
            true_negative += 1

    total = len(data)

    accuracy = correct / total if total else 0

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "correct": correct,
        "total": total,
        "accuracy": accuracy * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1_score": f1_score * 100,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative
    }


# 8. MAIN FUNCTION

def main():

    random.seed(42)

    records = load_dataset()

    print("Email dataset loaded:", len(records))

    genuine_count = sum(
        1 for _, label, _ in records if label == 1
    )

    spam_count = sum(
        1 for _, label, _ in records if label == 0
    )

    print("Genuine emails:", genuine_count)
    print("Spam emails:", spam_count)

    (
        training_data,
        testing_data,
        train_template_ids,
        test_template_ids
    ) = split_dataset(records)

    # Check template leakage
    print("\nTEMPLATE SPLIT RESULTS")

    print("Training templates:", len(train_template_ids))
    print("Testing templates:", len(test_template_ids))

    print(
        "Common templates:",
        train_template_ids & test_template_ids
    )

    # Build vocabulary using training data only
    vocabulary, unk_id = build_vocabulary(training_data)

    train_sequences = convert_to_sequences(
        training_data, vocabulary, unk_id
    )

    test_sequences = convert_to_sequences(
        testing_data, vocabulary, unk_id
    )

    print("\nVocabulary size:", len(vocabulary))
    print("UNK token ID:", unk_id)
    print("Training samples:", len(train_sequences))
    print("Testing samples:", len(test_sequences))

    model = RNN(
        vocab_size=len(vocabulary),
        hidden_size=16,
        learning_rate=0.02
    )

    print("\nStarting RNN Training...\n")

    epochs = 300

    for epoch in range(epochs):

        random.shuffle(train_sequences)

        total_loss = 0

        for sequence, label in train_sequences:

            loss = model.train_one(sequence, label)

            total_loss += loss

        average_loss = total_loss / len(train_sequences)

        if (epoch + 1) % 30 == 0:

            print(
                f"Epoch {epoch + 1}/{epochs}"
                f" - Loss: {average_loss:.4f}"
            )

    print("\nRNN Training Completed!")

    train_results = evaluate(model, train_sequences)
    test_results = evaluate(model, test_sequences)

    # TRAINING RESULTS

    print("\nTRAINING RESULTS")

    print(
        "Correct predictions:",
        train_results["correct"],
        "/",
        train_results["total"]
    )

    print(
        "Training accuracy:",
        f'{train_results["accuracy"]:.2f}%'
    )

    # TESTING RESULTS

    print("\nTESTING RESULTS")

    print(
        "Correct predictions:",
        test_results["correct"],
        "/",
        test_results["total"]
    )

    print(
        "Testing accuracy:",
        f'{test_results["accuracy"]:.2f}%'
    )

    print(
        "Spam Precision:",
        f'{test_results["precision"]:.2f}%'
    )

    print(
        "Spam Recall:",
        f'{test_results["recall"]:.2f}%'
    )

    print(
        "Spam F1-Score:",
        f'{test_results["f1_score"]:.2f}%'
    )

    # CONFUSION MATRIX

    print("\nCONFUSION MATRIX")

    print("Spam correctly identified:", test_results["tp"])
    print("Genuine incorrectly marked Spam:", test_results["fp"])
    print("Spam missed:", test_results["fn"])
    print("Genuine correctly identified:", test_results["tn"])

    # SAMPLE PREDICTIONS

    sample_emails = [
        "Please adopt this lovely puppy. Contact us for details.",
        "Send money for instant pet delivery.",
        "Congratulations, your pet adoption is approved.",
        "Pay immediately to receive your puppy.",
        "We are looking for a loving home for our kitten."
    ]

    print("\nSAMPLE EMAIL PREDICTIONS")

    for email in sample_emails:

        words = tokenize(email)

        sequence = [
            vocabulary.get(word, unk_id)
            for word in words
        ]

        result = model.predict(sequence)
        probability = model.predict_probability(sequence)

        print("\nEmail:", email)
        print("Prediction:", result)

        print(
            "Genuine probability:",
            f"{probability * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
