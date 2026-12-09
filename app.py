# Run:  streamlit run app.py

import pandas as pd
import streamlit as st

from predict import model, THRESHOLD, predict_ticket
from text_utils import clean_text

st.title("Student Support Ticket Classifier")
st.write("Type a complaint or query. The model predicts which department should handle it. "
         f"If its confidence is below {THRESHOLD:.0%}, the ticket is sent for manual review.")

text = st.text_area("Enter your complaint or query", height=120)

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please type something first.")
    else:
        category, confidence = predict_ticket(text)

        if category == "MANUAL REVIEW":
            st.warning(f"MANUAL REVIEW needed (confidence {confidence:.0%} is below {THRESHOLD:.0%})")
        else:
            st.success(f"Category: {category}  (confidence {confidence:.0%})")

        # show the probability of every category
        probs = model.predict_proba([clean_text(text)])[0]
        chart_data = pd.DataFrame({"category": model.classes_, "probability": probs}).set_index("category")
        st.bar_chart(chart_data)