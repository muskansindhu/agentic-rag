from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings
from src.rag import build_pipeline


def configure_page() -> None:
    st.set_page_config(page_title="QueryNest", layout="wide")
    st.title("QueryNest - Your Personal Document Assistant")
    st.write("Drop in a doc, ingest it, and ask questions.")


def init_state():
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = build_pipeline(Settings())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    return st.session_state.pipeline, st.session_state.messages


def save_uploads(upload_files, target_dir: str) -> None:
    if not upload_files:
        return
    upload_path = Path(target_dir)
    upload_path.mkdir(parents=True, exist_ok=True)
    for uploaded in upload_files:
        dest = upload_path / uploaded.name
        with dest.open("wb") as f:
            f.write(uploaded.read())
    st.success(f"Uploaded {len(upload_files)} files to {upload_path}.")


def render_sidebar(pipeline) -> bool:
    with st.sidebar:
        st.header("Data")
        data_dir = st.text_input("Data directory", value=pipeline.settings.data_dir)
        show_citations = st.checkbox("Show citations", value=False, key="show_citations")
        upload_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "ppt", "pptx", "xlsx", "xlsm", "txt"],
            accept_multiple_files=True,
        )
        save_uploads(upload_files, data_dir)
        if st.button("Ingest Data"):
            with st.spinner("Ingesting..."):
                count = pipeline.ingest(data_dir)
            st.success(f"Ingested {count} chunks.")
    return show_citations


def format_citation(citation: dict) -> str:
    cid = citation.get("id")
    src = citation.get("source")
    page = citation.get("page") or citation.get("slide") or citation.get("sheet")
    chunk = citation.get("chunk")
    details = []
    if page:
        details.append(f"page: {page}")
    if chunk:
        details.append(f"chunk: {chunk}")
    detail_text = ", ".join(details)
    suffix = f" ({detail_text})" if detail_text else ""
    return f"[{cid}] {src}{suffix}"


def render_messages(messages, show_citations: bool) -> None:
    st.header("Ask")
    for message in messages:
        with st.chat_message("user"):
            st.markdown(message["question"])
        with st.chat_message("assistant"):
            st.markdown(message["answer"])
            citations = message.get("citations", [])
            if citations and show_citations:
                with st.expander("Citations", expanded=False):
                    for citation in citations:
                        st.write(format_citation(citation))


def handle_question(pipeline, messages) -> None:
    question = st.chat_input("Ask a question about your documents")
    if not question:
        return
    with st.spinner("Thinking..."):
        result = pipeline.answer(question)
    messages.append(
        {"question": question, "answer": result.answer, "citations": result.citations}
    )
    st.rerun()


def main() -> None:
    configure_page()
    pipeline, messages = init_state()
    show_citations = render_sidebar(pipeline)
    render_messages(messages, show_citations=show_citations)
    handle_question(pipeline, messages)


if __name__ == "__main__":
    main()
