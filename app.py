from transformers import pipeline

print("Loading model... ⏳")

classifier = pipeline("sentiment-analysis")

print("Model loaded ✅")

while True:
    text = input("Enter text (or 'exit'): ")

    if text.lower() == "exit":
        break

    result = classifier(text)[0]

    print("Result:", result)
    print("------------------")