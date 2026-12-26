
import csv
import random
import os

random.seed(42)

# 8x8 pixel-art templates
CAT = [
    [0,0,0,1,1,0,0,0],
    [0,0,1,1,1,1,0,0],
    [0,1,1,1,1,1,1,0],
    [1,1,1,1,1,1,1,1],
    [1,1,0,1,1,0,1,1],
    [1,1,1,1,1,1,1,1],
    [0,1,1,0,0,1,1,0],
    [0,0,1,1,1,1,0,0]
]

DOG = [
    [0,0,1,0,0,1,0,0],
    [0,1,1,1,1,1,1,0],
    [1,1,1,1,1,1,1,1],
    [1,1,0,1,1,0,1,1],
    [1,1,1,1,1,1,1,1],
    [0,1,1,1,1,1,1,0],
    [0,0,1,1,1,1,0,0],
    [0,0,0,1,1,0,0,0]
]

genuine_emails = [
    "loving cat needs caring home",
    "friendly dog available for adoption",
    "please adopt this sweet puppy",
    "looking for loving pet family",
    "rescue kitten needs safe home",
    "happy puppy needs new family",
    "gentle cat seeks loving family",
    "kind people can adopt today",
    "healthy dog needs caring owner",
    "sweet kitten available for adoption"
]

spam_emails = [
    "pay now get free puppy",
    "urgent payment claim your pet",
    "send money for instant delivery",
    "limited offer pay immediately now",
    "click link claim free kitten",
    "transfer money to reserve puppy",
    "urgent deal pay advance today",
    "free pet pay shipping charges",
    "send payment claim your dog",
    "guaranteed pet delivery pay now"
]


def generate_image(template):
    grid = []

    for row in template:
        new_row = []

        for pixel in row:
            value = pixel * 0.8 + random.uniform(0, 0.2)
            value = max(0.0, min(1.0, value))
            new_row.append(round(value, 2))

        grid.extend(new_row)

    return ",".join(map(str, grid))


def create_dataset():
    dataset = []
    sample_id = 1

    # 50 Legit Cat + 50 Legit Dog
    for pet_type in ["Cat", "Dog"]:

        template = CAT if pet_type == "Cat" else DOG

        for _ in range(50):

            image = generate_image(template)
            email = random.choice(genuine_emails)

            account_age = random.randint(60, 1500)
            adoption_fee = random.randint(500, 5000)

            dataset.append({
                "sample_id": sample_id,
                "image_grid": image,
                "email_text": email,
                "account_age_days": account_age,
                "adoption_fee": adoption_fee,
                "image_label": pet_type,
                "email_label": "Genuine",
                "label": "Legit " + pet_type + " Listing"
            })

            sample_id += 1

    # 50 Spam listings
    for _ in range(50):

        pet_type = random.choice(["Cat", "Dog"])
        template = CAT if pet_type == "Cat" else DOG

        image = generate_image(template)
        email = random.choice(spam_emails)

        account_age = random.randint(0, 30)
        adoption_fee = random.randint(10000, 50000)

        dataset.append({
            "sample_id": sample_id,
            "image_grid": image,
            "email_text": email,
            "account_age_days": account_age,
            "adoption_fee": adoption_fee,
            "image_label": pet_type,
            "email_label": "Spam",
            "label": "Spam / Fake Listing"
        })

        sample_id += 1

    random.shuffle(dataset)

    os.makedirs("data", exist_ok=True)

    with open("data/dataset.csv", "w", newline="") as file:

        fieldnames = [
            "sample_id",
            "image_grid",
            "email_text",
            "account_age_days",
            "adoption_fee",
            "image_label",
            "email_label",
            "label"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(dataset)

    print("Dataset generated successfully!")
    print("Total samples:", len(dataset))
    print("File location: data/dataset.csv")


if __name__ == "__main__":
    create_dataset()
