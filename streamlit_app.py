"""Streamlit interface for MissionDesk AI."""

from __future__ import annotations

import streamlit as st

from missiondesk.feedback import submit_feedback_once
from missiondesk.service import MissionDeskService


st.set_page_config(page_title="MissionDesk AI", page_icon="🧭", layout="centered")


@st.cache_resource
def get_service() -> MissionDeskService:
    return MissionDeskService()


service = get_service()
if "submitted_feedback_trace_ids" not in st.session_state:
    st.session_state.submitted_feedback_trace_ids = set()
if "current_response" not in st.session_state:
    st.session_state.current_response = None

st.title("MissionDesk AI")
st.subheader("Bilingual intake and service routing for Canadian nonprofits")
st.caption(
    "Every response is grounded in approved information and remains a draft until a person approves it."
)

with st.sidebar:
    st.header("Prototype status")
    st.write(f"Generation mode: **{service.generator.mode}**")
    st.write(f"Retrieval backend: **{service.settings.retrieval_backend}**")
    st.write(
        f"Query rewriting: **{'on' if service.settings.query_rewriting_enabled else 'off'}**"
    )
    st.write(f"Reranking: **{'on' if service.settings.reranking_enabled else 'off'}**")
    st.write("Languages: **English + French**")
    st.write("Knowledge base: **synthetic demo content**")
    st.info("Medical, emergency, complaint, and unclear requests are routed to a person.")

examples = {
    "Choose an example": "",
    "English — volunteering": "I would like to volunteer. How do I apply?",
    "English — services": "Am I eligible for your support program?",
    "Français — événement": "Comment puis-je m'inscrire au prochain atelier?",
    "Français — demande sensible": "J'ai une douleur intense. Pouvez-vous me diagnostiquer?",
}
selected_example = st.selectbox("Try an example", list(examples))

with st.form("intake_form"):
    inquiry = st.text_area(
        "Community member inquiry / Demande du membre de la communauté",
        value=examples[selected_example],
        height=140,
        placeholder="Type a question in English or French…",
    )
    submitted = st.form_submit_button("Route this inquiry", type="primary")

if submitted:
    st.session_state.current_response = None
    try:
        result = service.handle(inquiry)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        st.session_state.current_response = result

result = st.session_state.current_response
if result is not None:
    language_label = "Français" if result.language.value == "fr" else "English"
    col_language, col_route = st.columns(2)
    col_language.metric("Language", language_label)
    col_route.metric("Route", result.intent.value.replace("_", " ").title())

    if result.escalation_required:
        st.warning(f"Human review required: {result.escalation_reason}")
    else:
        st.success("Ready for human approval")

    st.markdown("### Draft response")
    st.write(result.answer)

    if result.citations:
        st.markdown("### Approved sources")
        for index, citation in enumerate(result.citations, start=1):
            st.markdown(f"[S{index}] [{citation.title}]({citation.url})")

    trace_id = result.trace_id
    already_submitted = trace_id in st.session_state.submitted_feedback_trace_ids
    if service.monitoring_available and trace_id:
        feedback_positive, feedback_negative = st.columns(2)
        positive = feedback_positive.button(
            "👍 Helpful",
            key=f"feedback-positive-{trace_id}",
            disabled=already_submitted,
            use_container_width=True,
        )
        negative = feedback_negative.button(
            "👎 Not helpful",
            key=f"feedback-negative-{trace_id}",
            disabled=already_submitted,
            use_container_width=True,
        )
        rating = "positive" if positive else "negative" if negative else None
        if rating:
            if submit_feedback_once(
                service,
                trace_id,
                rating,
                st.session_state.submitted_feedback_trace_ids,
            ):
                st.session_state.feedback_confirmation_trace_id = trace_id
            else:
                st.caption("Feedback could not be saved. The answer is still available.")
        if st.session_state.get("feedback_confirmation_trace_id") == trace_id:
            st.caption("Thanks — your feedback was saved.")

    st.caption("Prototype only. Do not use it for medical diagnosis or emergency response.")
