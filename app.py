"""Personal AI agent - step 1: a chat you can open on laptop and phone."""
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

MODEL = "gemini-3.8-flash"  # change here if Google renames the model
HISTORY_LIMIT = 20  # messages sent to the model, to stay inside free limits
SYSTEM = SystemMessage(
    "You are Osama's personal assistant. Be short and direct. "
    "Reply in the language he writes in (Arabic or English). "
    "You cannot send, post or search anything yet; say so if asked."
)

st.set_page_config(page_title="My Agent", page_icon="🤖")
st.title("My Agent")

# The key lives in Streamlit secrets, never in this file.
try:
    api_key = st.secrets["GOOGLE_API_KEY"]
except (FileNotFoundError, KeyError):
    st.error("GOOGLE_API_KEY is missing. Add it to your Streamlit secrets.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("New chat"):
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
        st.markdown(msg.text)

if prompt := st.chat_input("Ask me anything"):
    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages + [HumanMessage(prompt)]
    with st.chat_message("assistant"):
        try:
            llm = ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key)
            chunks = llm.stream([SYSTEM] + history[-HISTORY_LIMIT:])
            answer = st.write_stream(str(c.text) for c in chunks)
        except Exception as err:  # show the problem instead of crashing
            print(f"Model error: {err}")
            st.error("The model did not answer. Free limit reached, wrong key, "
                     "or wrong model name. Details are in the app log.")
            st.stop()

    # Saved only after a successful answer, so a failed try can be repeated.
    st.session_state.messages = history + [AIMessage(answer)]
