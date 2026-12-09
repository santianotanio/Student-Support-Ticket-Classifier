import random
import pandas as pd

random.seed(42)
N_PER_CLASS = 110

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]

CATEGORIES = {
    "academics": {
        "templates": [
            "I have a doubt in {subject}, can I meet the professor",
            "when will the {exam} timetable for {subject} be released",
            "the {subject} class on {day} was cancelled, please reschedule it",
            "my {exam} marks for {subject} are not updated",
            "I need study material for {subject}",
            "my {subject} lab attendance is wrongly marked",
            "request to revaluate my {subject} {exam} paper",
            "the syllabus of {subject} has not been shared yet",
            "{subject} assignment deadline is too close, request extension",
            "I missed the {exam} of {subject} due to illness, can I get a re-exam",
            "the faculty for {subject} is not covering the full syllabus",
            "how can I change my elective from {subject}",
        ],
        "slots": {
            "subject": ["maths", "physics", "chemistry", "python", "data structures",
                        "digital electronics", "english", "dbms", "operating systems"],
            "exam": ["midterm", "final exam", "quiz", "internal test", "practical exam"],
            "day": DAYS,
        },
    },
    "hostel": {
        "templates": [
            "the {thing} in my room is {problem}",
            "the {thing} in block {block} has been {problem} since {day}",
            "please fix the {thing} in my hostel room",
            "I want a room change from block {block}",
            "mess food quality is very bad today",
            "the warden is not responding about the {thing}",
            "there is a late entry problem at the hostel gate",
            "my roommate is creating disturbance at night",
            "need outing permission for {day}",
            "the {thing} in the hostel is {problem}, please repair",
            "there is no hot water in block {block} bathroom",
            "mess timings are not suitable for students with late classes",
        ],
        "slots": {
            "thing": ["fan", "water heater", "bed", "mattress", "bathroom", "laundry machine",
                      "window", "cupboard", "room light", "water cooler", "washroom tap"],
            "problem": ["not working", "broken", "dirty", "leaking", "making noise"],
            "block": ["a", "b", "c", "d"],
            "day": DAYS,
        },
    },
    "technical support": {
        "templates": [
            "my {device} is {problem}",
            "I cannot login to the {device}, it says invalid password",
            "unable to reset the password of my {device}",
            "the {device} keeps {problem2}",
            "please install {software} on the lab computers",
            "I get an error message while opening the {device}",
            "the {device} has been {problem} since {day}",
            "need help setting up {software} on my laptop",
            "the {device} is not accessible from my account",
            "my {device} is not connecting to the internet",
        ],
        "slots": {
            "device": ["laptop", "university email", "lms portal", "projector", "lab computer",
                       "wifi", "printer", "vpn", "student portal login", "online classroom link"],
            "problem": ["not working", "very slow", "crashing", "not opening", "showing an error"],
            "problem2": ["crashing", "freezing", "disconnecting", "restarting"],
            "software": ["python", "matlab", "vs code", "zoom", "anaconda", "an antivirus"],
            "day": DAYS,
        },
    },
    "administration": {
        "templates": [
            "I need a {document} urgently",
            "how do I apply for a {document}",
            "my semester fee payment is not shown in the receipt",
            "the scholarship amount has not been credited yet",
            "please update my mobile number in the university records",
            "I want a refund of my caution deposit",
            "what is the last date to submit the {document} form",
            "there is a spelling mistake in my name on the {document}",
            "I lost my {document}, how do I get a duplicate",
            "request to extend the fee payment deadline by {n} days",
            "which office issues the {document}",
            "my admission documents verification is still pending",
        ],
        "slots": {
            "document": ["bonafide certificate", "transcript", "id card", "fee receipt",
                         "migration certificate", "no objection certificate", "scholarship form",
                         "character certificate"],
            "n": ["5", "7", "10", "15"],
        },
    },
}

PREFIXES = ["", "", "", "please help, ", "hello sir, ", "urgent: ", "hi, ", "kindly check, "]
SUFFIXES = ["", "", "", " please resolve it", " thank you", " need help", " kindly look into it"]

HAND_WRITTEN = {
    "academics": [
        "my hall ticket for the exam is not generated",
        "professor has not uploaded the lecture notes",
        "can I get the previous year question papers",
        "the internal marks are wrongly calculated",
        "there is a clash between two exam dates",
        "I want to know the attendance percentage required to write exams",
        "my project guide is not available for review",
        "the lab manual for chemistry is missing",
    ],
    "hostel": [
        "wifi is not working in my hostel room",
        "the hostel mess is serving stale food",
        "water is not coming in the third floor washroom",
        "I am not able to sleep because of loud music in the next room",
        "my room key is lost, need a duplicate from warden",
        "hostel fees receipt is needed for the warden",
        "cockroaches in my hostel room",
        "the gate closes too early, please extend the timing",
    ],
    "technical support": [
        "the lms portal is not showing my attendance",
        "projector in the classroom is not working",
        "I forgot my university email password",
        "the exam portal is not loading",
        "the fee payment page is not opening",
        "cannot connect to the campus wifi on my phone",
        "my account got locked after wrong password attempts",
        "software license for matlab has expired",
    ],
    "administration": [
        "I did not receive my id card yet",
        "need a letter for bank account opening",
        "the hostel fee was deducted twice from my account",
        "please issue my degree certificate",
        "my scholarship documents are rejected, what to do",
        "I want to withdraw from the university, what is the process",
        "name correction needed in my marksheet",
        "office timings for the registrar",
    ],
}

rows = []
for label, info in CATEGORIES.items():
    for _ in range(N_PER_CLASS):
        template = random.choice(info["templates"])
        chosen = {name: random.choice(options) for name, options in info["slots"].items()}
        text = template.format(**chosen)
        text = random.choice(PREFIXES) + text + random.choice(SUFFIXES)
        rows.append((text, label))

for label, sentences in HAND_WRITTEN.items():
    for s in sentences:
        rows.append((s, label))

df = pd.DataFrame(rows, columns=["text", "label"])
df = df.drop_duplicates(subset="text")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("data/tickets.csv", index=False)

print("Total examples:", len(df))
print(df["label"].value_counts())