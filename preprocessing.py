
import csv
import re
import ast


class Preprocessor:

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.data = []

    # Step 1: Load Dataset
    def load_data(self):

        with open(self.dataset_path, "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)
            self.data = list(reader)

        print("Dataset loaded successfully!")
        print("Total records:", len(self.data))

    # Step 2: Clean Email Text
    def clean_email(self, email):

        email = email.lower()

        # Remove special characters
        email = re.sub(r"[^a-z0-9\s]", "", email)

        # Split email into words
        words = email.split()

        return words

    # Step 3: Normalize Numerical Data
    def normalize(self, value, maximum):

        if maximum == 0:
            return 0.0

        return float(value) / maximum

    # Step 4: Preprocess Dataset
    def preprocess(self):

        processed_data = []

        # Find maximum values for normalization
        max_age = max(
            float(row["account_age_days"])
            for row in self.data
        )

        max_fee = max(
            float(row["adoption_fee"])
            for row in self.data
        )

        for row in self.data:

            # Image preprocessing
            image = ast.literal_eval(row["image_grid"])

            image = [
                float(pixel)
                for pixel in image
            ]

            # Email preprocessing
            email = self.clean_email(row["email_text"])

            # Account age normalization
            account_age = self.normalize(
                float(row["account_age_days"]),
                max_age
            )

            # Adoption fee normalization
            adoption_fee = self.normalize(
                float(row["adoption_fee"]),
                max_fee
            )

            # Store processed data
            processed_data.append({

                "image": image,

                "email": email,

                "account_age": account_age,

                "adoption_fee": adoption_fee,

                "image_label": row["image_label"],

                "email_label": row["email_label"],

                "label": row["label"]

            })

        print("Preprocessing completed!")

        return processed_data


# Main Program
if __name__ == "__main__":

    processor = Preprocessor("data/dataset.csv")

    # Load dataset
    processor.load_data()

    # Preprocess dataset
    processed_data = processor.preprocess()

    # Display first record
    print("\nFirst Processed Record:")

    print(processed_data[0])

    # Display image size
    print("\nImage pixels:", len(processed_data[0]["image"]))

    # Display email words
    print("Email words:", processed_data[0]["email"])

    # Display normalized values
    print("Normalized account age:",
          processed_data[0]["account_age"])

    print("Normalized adoption fee:",
          processed_data[0]["adoption_fee"])

    print("\nTotal processed records:", len(processed_data))
