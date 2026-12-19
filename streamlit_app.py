"""Streamlit review interface for the FastAPI ticket assistant."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="Support Ticket Assistant", page_icon="🎧", layout="wide")
st.title("🎧 Support Ticket Assistant")
st.caption("Classify a ticket, find guide passages, and prepare a reply for agent review.")

API_URL = os.getenv("SUPPORT_API_URL", "http://127.0.0.1:8000").rstrip("/")

with st.form("ticket_form"):
    subject = st.text_input("Ticket subject", max_chars=500, placeholder="Brief issue summary")
    body = st.text_area("Customer message", height=220, max_chars=20_000, placeholder="Paste the ticket details")
    submitted = st.form_submit_button("Analyze ticket", type="primary", width="stretch")

if submitted:
    if not subject.strip() or not body.strip():
        st.error("Please enter both a subject and customer message.")
    else:
        try:
            with st.spinner("Analyzing ticket…"):
                response = requests.post(
                    f"{API_URL}/tickets/analyze",
                    json={"subject": subject, "body": body},
                    timeout=180,
                )
            if not response.ok:
                detail = response.json().get("detail", response.text)
                st.error(f"Analysis failed: {detail}")
            else:
                result = response.json()
                st.session_state["ticket_result"] = result
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")

result = st.session_state.get("ticket_result")
if result:
    st.divider()
    st.subheader("Ticket analysis")
    cols = st.columns(len(result.get("predictions", {})) or 1)
    for col, (name, value) in zip(cols, result.get("predictions", {}).items()):
        col.metric(name.title(), value)

    with st.expander("Masked ticket text", expanded=False):
        st.write(result.get("masked_ticket", ""))

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Retrieved sources")
        sources = result.get("retrieved_sources", [])
        if sources:
            for source in sources:
                st.markdown(f"- {source}")
        else:
            st.info("No sources were retrieved.")
    with right:
        st.subheader("Suggested reply")
        st.text_area("Draft for review", value=result.get("suggested_reply", ""), height=220, key="draft_reply")
        st.warning("Review and edit this draft before sending. The app does not send replies.")
        st.caption("Human approval required")
