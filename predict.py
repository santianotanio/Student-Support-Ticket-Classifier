import joblib
from text_utils import clean_text

THRESHOLD = 0.60
model = joblib.load("model.pkl")


def predict_ticket(text):
    cleaned = clean_text(text)
    if cleaned == "":
        return "MANUAL REVIEW", 0.0
    probs = model.predict_proba([cleaned])[0]
    confidence = probs.max()
    category = model.classes_[probs.argmax()]
    if confidence < THRESHOLD:
        return "MANUAL REVIEW", confidence
    return category, confidence


def show(text):
    category, confidence = predict_ticket(text)
    print(f"{text!r}\n   {category}  (confidence {confidence:.2f})\n")


if __name__ == "__main__":
    test_cases = {
        "UNSEEN (clear) examples": [
            "the fan in my hostel room is not working",
            "my internal marks for physics are not updated",
            "the laptop in the lab keeps crashing",
            "I need a fee receipt urgently",
            "when will the results of the final exam be declared",
        ],
        "UNSEEN but LOW-CONFIDENCE examples (model has not seen these words much)": [
            "the water cooler on my floor has stopped working",
            "wifi is very slow in my room",
        ],
        "AMBIGUOUS examples": [
            "I have a problem",
            "please help me",
            "fee portal is down and hostel warden is asking for the receipt",
        ],
        "IRRELEVANT examples": [
            "what is the capital of France",
            "who won the cricket match yesterday",
            "asdfgh qwerty",
            "",
        ],
    }
    for group, texts in test_cases.items():
        print("\n")
        print(group)
        print("\n")
        for t in texts:
            show(t)

    print("Now type your own tickets (type 'quit' to stop).")
    while True:
        text = input("\nTicket: ")
        if text.strip().lower() == "quit":
            break
        show(text)