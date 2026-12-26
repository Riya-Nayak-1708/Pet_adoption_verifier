
import csv
import random
import os

random.seed(42)

genuine_templates = [
    "We are looking for a loving home for our {pet}.",
    "Our {pet} is ready for adoption and needs a caring family.",
    "Please contact us if you are interested in adopting this {pet}.",
    "This {pet} is vaccinated and available for adoption.",
    "We want to find a safe and happy home for our {pet}.",
    "Our rescued {pet} deserves a kind and responsible owner.",
    "The {pet} is friendly and enjoys spending time with people.",
    "We are searching for an experienced pet owner for our {pet}.",
    "You can visit and meet the {pet} before deciding to adopt.",
    "The adoption process includes a basic meeting with the family.",
    "Our {pet} has been examined by a veterinarian.",
    "Please share your details if you wish to adopt this {pet}.",
    "We rescued this {pet} and are helping it find a permanent home.",
    "The {pet} is looking for a family that can provide proper care.",
    "We would like to discuss the adoption requirements with you.",
    "The adoption details and medical records can be shared with interested families.",
    "We are arranging a meeting for people interested in our {pet}.",
    "Our {pet} needs a peaceful home with caring people.",
    "Please let us know about your experience with pets.",
    "We want to make sure our {pet} goes to a responsible family."
]

spam_templates = [
    "Send {amount} immediately to receive your pet without any delay.",
    "Pay now to guarantee instant delivery of your {pet}.",
    "Transfer money today or you will lose this special offer.",
    "Send your bank details to complete the adoption immediately.",
    "Pay the registration fee urgently to reserve your {pet}.",
    "Guaranteed pet delivery anywhere without verification.",
    "Send payment first and we will arrange delivery of the {pet}.",
    "You have won a free pet but must pay a processing charge.",
    "Share your password and payment details to confirm adoption.",
    "Make an urgent transfer to avoid cancellation of your booking.",
    "Pay a large advance amount before we show you the animal.",
    "Your {pet} will be shipped after instant online payment.",
    "Send money through an unverified payment account immediately.",
    "Do not ask questions, just transfer the adoption fee now.",
    "Pay today to claim your special pet delivery reward.",
    "We need your banking information to release the {pet}.",
    "Send the full amount before asking for any documents.",
    "Limited time offer, transfer money to get your {pet}.",
    "Pay an extra charge to unlock your free pet delivery.",
    "Your adoption is approved only after immediate payment."
]

pets = ["puppy", "kitten", "dog", "cat"]
amounts = ["5000 rupees", "8000 rupees", "10000 rupees", "20000 rupees"]
genuine_variations = [
    "You can ask us for more information.",
    "A meeting can be arranged with prior discussion.",
    "We want the animal to be comfortable in its new home.",
    "Please make a responsible decision before adopting.",
    "We can share further details about its care."
]

spam_variations = [
    "This offer expires very soon.",
    "Do not contact anyone else about this offer.",
    "Complete the transaction without delay.",
    "The payment must be made online.",
    "Act quickly to avoid losing this opportunity."
]

records = []

# Generate 100 genuine emails
for i in range(100):

    template = genuine_templates[i % len(genuine_templates)]

    email = template.format(
        pet=random.choice(pets)
    )

    email += " " + random.choice(genuine_variations)

    records.append({
        "email_id": f"G{i + 1}",
        "template_id": f"G_T{(i % len(genuine_templates)) + 1:02d}",
        "email_text": email,
        "email_label": "Genuine"
    })


# Generate 100 spam emails
for i in range(100):

    template = spam_templates[i % len(spam_templates)]

    email = template.format(
        pet=random.choice(pets),
        amount=random.choice(amounts)
    )

    email += " " + random.choice(spam_variations)

    records.append({
        "email_id": f"S{i + 1}",
        "template_id": f"S_T{(i % len(spam_templates)) + 1:02d}",
        "email_text": email,
        "email_label": "Spam"
    })


# Shuffle dataset
random.shuffle(records)

# Save CSV
os.makedirs("data", exist_ok=True)

with open(
    "data/email_dataset.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["email_id", "template_id", "email_text", "email_label"]
    )

    writer.writeheader()
    writer.writerows(records)


print("Email dataset created successfully!")
print("Total emails:", len(records))
print(
    "Genuine emails:",
    sum(1 for r in records if r["email_label"] == "Genuine")
)
print(
    "Spam emails:",
    sum(1 for r in records if r["email_label"] == "Spam")
)
print("Saved at: data/email_dataset.csv")
