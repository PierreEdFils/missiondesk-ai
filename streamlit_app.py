"""Streamlit interface for MissionDesk AI."""

from __future__ import annotations

import streamlit as st

from missiondesk.service import MissionDeskService


st.set_page_config(page_title="MissionDesk AI", page_icon="🧭", layout="centered")


@st.cache_resource
def get_service() -> MissionDeskService:
    return MissionDeskService()


service = get_service()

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
    try:
        result = service.handle(inquiry)
    except ValueError as exc:
        st.warning(str(exc))
    else:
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

        st.caption("Prototype only. Do not use it for medical diagnosis or emergency response.")
