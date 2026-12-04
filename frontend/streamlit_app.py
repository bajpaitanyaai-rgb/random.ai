import streamlit as st
import requests

st.title("📚 Stock Market RAG Chatbot")

question = st.text_input(
    "Ask Question"
)

if st.button("Submit"):

    response = requests.post(
        "http://localhost:8000/chat",
        json={
            "query": question
        }
    )

    result = response.json()

    st.write("### Answer")

    st.write(
        result["answer"]
    )

    st.write("### Sources")

    for source in result["sources"]:
        st.write(source)