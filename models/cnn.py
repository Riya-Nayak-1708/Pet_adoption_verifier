
import csv
import ast
import random
import math


class CNN:
    def __init__(self, num_filters=4, learning_rate=0.01):
        self.num_filters = num_filters
        self.learning_rate = learning_rate

        # 4 convolution filters, each of size 3x3
        self.filters = []

        for _ in range(num_filters):
            kernel = [
                [random.uniform(-0.5, 0.5) for _ in range(3)]
                for _ in range(3)
            ]
            self.filters.append(kernel)

        self.conv_biases = [0.1 for _ in range(num_filters)]

        # 8x8 image -> 6x6 convolution -> 3x3 pooling
        # 4 filters * 3 * 3 = 36 input features
        self.dense_weights = [
            random.uniform(-0.2, 0.2) for _ in range(num_filters * 9)
        ]
        self.dense_bias = 0.0

    def sigmoid(self, x):
        x = max(-50, min(50, x))
        return 1 / (1 + math.exp(-x))

    def forward(self, image):
        all_features = []
        conv_cache = []

        for f in range(self.num_filters):
            kernel = self.filters[f]
            feature_map = []
            activated_map = []

            # Convolution: 8x8 -> 6x6
            for i in range(6):
                row = []
                activated_row = []

                for j in range(6):
                    value = self.conv_biases[f]

                    for ki in range(3):
                        for kj in range(3):
                            value += (
                                image[i + ki][j + kj]
                                * kernel[ki][kj]
                            )

                    row.append(value)
                    activated_row.append(max(0, value))

                feature_map.append(row)
                activated_map.append(activated_row)

            # Max pooling: 6x6 -> 3x3
            pooled = []
            pool_positions = []

            for i in range(0, 6, 2):
                pooled_row = []
                position_row = []

                for j in range(0, 6, 2):
                    best_value = -float("inf")
                    best_position = (i, j)

                    for pi in range(i, i + 2):
                        for pj in range(j, j + 2):
                            value = activated_map[pi][pj]

                            if value > best_value:
                                best_value = value
                                best_position = (pi, pj)

                    pooled_row.append(best_value)
                    position_row.append(best_position)

                pooled.append(pooled_row)
                pool_positions.append(position_row)

            for row in pooled:
                all_features.extend(row)

            conv_cache.append({
                "feature_map": feature_map,
                "activated_map": activated_map,
                "pool_positions": pool_positions
            })

        # Fully connected layer
        total = self.dense_bias

        for i in range(len(all_features)):
            total += all_features[i] * self.dense_weights[i]

        prediction = self.sigmoid(total)

        return prediction, all_features, conv_cache

    def train_one(self, image, target):
        prediction, features, conv_cache = self.forward(image)

        # Output layer gradient
        output_delta = prediction - target

        # Calculate dense gradients
        dense_gradients = [
            output_delta * feature for feature in features
        ]

        bias_gradient = output_delta

        # Calculate feature gradients using OLD dense weights
        feature_gradients = [
            output_delta * weight
            for weight in self.dense_weights
        ]

        # Prepare convolution gradients
        filter_gradients = [
            [[0.0 for _ in range(3)] for _ in range(3)]
            for _ in range(self.num_filters)
        ]

        conv_bias_gradients = [0.0 for _ in range(self.num_filters)]

        feature_index = 0

        for f in range(self.num_filters):
            cache = conv_cache[f]

            activated_map = cache["activated_map"]
            pool_positions = cache["pool_positions"]

            # Gradient of the 6x6 activated feature map
            activation_gradients = [
                [0.0 for _ in range(6)]
                for _ in range(6)
            ]

            # Backpropagation through max pooling
            for i in range(3):
                for j in range(3):
                    gradient = feature_gradients[feature_index]
                    feature_index += 1

                    pi, pj = pool_positions[i][j]
                    activation_gradients[pi][pj] += gradient

            # Backpropagation through ReLU and convolution
            for i in range(6):
                for j in range(6):

                    # ReLU derivative
                    if cache["feature_map"][i][j] <= 0:
                        continue

                    gradient = activation_gradients[i][j]

                    conv_bias_gradients[f] += gradient

                    for ki in range(3):
                        for kj in range(3):
                            filter_gradients[f][ki][kj] += (
                                gradient * image[i + ki][j + kj]
                            )

        # Update dense layer
        for i in range(len(self.dense_weights)):
            self.dense_weights[i] -= (
                self.learning_rate * dense_gradients[i]
            )

        self.dense_bias -= self.learning_rate * bias_gradient

        # Update convolution filters
        for f in range(self.num_filters):
            for i in range(3):
                for j in range(3):
                    self.filters[f][i][j] -= (
                        self.learning_rate * filter_gradients[f][i][j]
                    )

            self.conv_biases[f] -= (
                self.learning_rate * conv_bias_gradients[f]
            )

        # Binary cross-entropy loss
        epsilon = 1e-10
        loss = -(
            target * math.log(prediction + epsilon)
            + (1 - target) * math.log(1 - prediction + epsilon)
        )

        return loss

    def predict(self, image):
        prediction, _, _ = self.forward(image)

        if prediction >= 0.5:
            return "Dog"

        return "Cat"


def load_dataset():
    images = []
    labels = []

    with open("data/dataset.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            pixels = ast.literal_eval(row["image_grid"])

            image = [
                pixels[i:i + 8]
                for i in range(0, 64, 8)
            ]

            label = 1 if row["image_label"] == "Dog" else 0

            images.append(image)
            labels.append(label)

    return images, labels


def split_dataset(images, labels):
    cat_samples = []
    dog_samples = []

    for image, label in zip(images, labels):
        if label == 0:
            cat_samples.append((image, label))
        else:
            dog_samples.append((image, label))

    random.shuffle(cat_samples)
    random.shuffle(dog_samples)

    cat_split = int(len(cat_samples) * 0.8)
    dog_split = int(len(dog_samples) * 0.8)

    training_data = (
        cat_samples[:cat_split] + dog_samples[:dog_split]
    )

    testing_data = (
        cat_samples[cat_split:] + dog_samples[dog_split:]
    )

    random.shuffle(training_data)
    random.shuffle(testing_data)

    return training_data, testing_data


def evaluate(model, data):
    correct = 0

    for image, actual_label in data:
        prediction = model.predict(image)

        predicted_label = 1 if prediction == "Dog" else 0

        if predicted_label == actual_label:
            correct += 1

    accuracy = (correct / len(data)) * 100 if data else 0

    return correct, accuracy


def main():
    random.seed(42)

    images, labels = load_dataset()

    print("Dataset loaded:", len(images))

    print("Cat images:", labels.count(0))
    print("Dog images:", labels.count(1))

    training_data, testing_data = split_dataset(images, labels)

    print("Training samples:", len(training_data))
    print("Testing samples:", len(testing_data))

    model = CNN(num_filters=4, learning_rate=0.01)

    print("\nStarting Improved CNN Training...\n")

    epochs = 300

    for epoch in range(epochs):
        random.shuffle(training_data)

        total_loss = 0

        for image, label in training_data:
            loss = model.train_one(image, label)
            total_loss += loss

        average_loss = total_loss / len(training_data)

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.4f}"
            )

    print("\nCNN Training Completed!")

    train_correct, train_accuracy = evaluate(model, training_data)
    test_correct, test_accuracy = evaluate(model, testing_data)

    print("\nTraining Results:")
    print("Correct predictions:", train_correct)
    print("Training accuracy:", f"{train_accuracy:.2f}%")

    print("\nTesting Results:")
    print("Correct predictions:", test_correct)
    print("Total testing samples:", len(testing_data))
    print("Test Accuracy:", f"{test_accuracy:.2f}%")


if __name__ == "__main__":
    main()
