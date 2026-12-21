"""Streamlit UI for Task 4: AI Chatbot with Memory and Guardrails."""

from __future__ import annotations

import streamlit as st

from chatbot import SupportChatbot

st.set_page_config(page_title="TechGear Support Chatbot", page_icon="🛡️", layout="wide")
st.title("🛡️ AI Support Chatbot with Memory & Guardrails")
st.caption("Customer support assistant with rolling memory summarization, PII blocking, and off-topic/safety refusals.")

with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Provider", ["mock", "openai", "anthropic", "gemini", "ollama"], index=0)
    if st.button("Reset Conversation"):
        st.session_state.bot = SupportChatbot(provider=provider)
        st.session_state.messages = []
        st.rerun()

if "bot" not in st.session_state or st.session_state.bot.provider != provider:
    st.session_state.bot = SupportChatbot(provider=provider)
    st.session_state.messages = []

bot: SupportChatbot = st.session_state.bot

with st.sidebar:
    st.subheader("Memory State")
    st.metric("Recent Turns Stored", len(bot.memory.turns))
    st.metric("Summarizations Triggered", bot.memory.summarization_count)
    if bot.memory.summary:
        st.info(f"**Rolling Summary:** {bot.memory.summary}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about orders, shipping, refunds, billing, or warranty...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    result = bot.respond(prompt)
    st.session_state.messages.append({"role": "assistant", "content": result.reply})
    with st.chat_message("assistant"):
        st.markdown(result.reply)
