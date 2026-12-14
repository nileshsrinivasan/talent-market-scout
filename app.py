"""Minimal web UI (Streamlit) that handles the pause.   Run:  streamlit run app.py"""
import os
import uuid

import streamlit as st

# On Streamlit Community Cloud, keys come from "Secrets" instead of a .env file.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from scout.config import missing_config  # noqa: E402  (must come after secrets are loaded)
from scout.graph import build_graph  # noqa: E402
from scout.llm import LLMError, check_llm  # noqa: E402
from scout.runner import Finished, Paused, resume_run, start_run  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")
st.title("📊 Talent Market Scout")
st.caption("Turn a hiring request into an evidence-backed market brief.")


@st.cache_resource
def get_graph():
    return build_graph()   # one graph + MemorySaver shared by all reruns of this app


S = st.session_state
S.setdefault("thread_id", None)
S.setdefault("result", None)

if (missing := missing_config()):
    st.error("Missing settings: " + ", ".join(missing) + ". Add them to your .env file (or Streamlit Secrets).")
    st.stop()


def run(fn, *a):
    try:
        with st.status("Agent is working...", expanded=True) as status:
            if S.get("checked") is None:
                check_llm()
                S.checked = True
            S.result = fn(*a, on_step=lambda n: status.write(f"✔ {n}"))
            status.update(label="Done (or waiting for you)", state="complete")
    except LLMError as exc:
        S.result = None
        st.error(str(exc))
        st.stop()


# ---------------------------------------------------------------- input ------
if S.result is None:
    with st.form("request"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Role", placeholder="Data Analyst")
        location = c2.text_input("Location", placeholder="Bangalore")
        details = st.text_input("Details (optional)", placeholder="senior, remote, salary in INR...")
        approve = st.checkbox("Let me approve the search plan before fetching (second pause)")
        go = st.form_submit_button("Build market brief", type="primary")
    if go:
        if not role.strip():
            st.warning("Please enter a role.")
        else:
            S.thread_id = str(uuid.uuid4())
            run(start_run, get_graph(), HiringRequest(role=role, location=location, details=details),
                S.thread_id, approve)
            st.rerun()

# ---------------------------------------------------------------- pause ------
elif isinstance(S.result, Paused):
    p = S.result
    if p.kind == "clarify":
        st.subheader("The agent needs a bit more information")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(p.payload["questions"])]
            sent = st.form_submit_button("Continue", type="primary")
        if sent:
            run(resume_run, get_graph(), S.thread_id, answers)
            st.rerun()
    else:
        st.subheader("Approve the search plan")
        st.json(p.payload["plan"])
        with st.form("approve"):
            edit = st.text_input("Want a change? Describe it (leave empty to approve)",
                                 placeholder="only last 14 days, add 'BI Analyst'")
            sent = st.form_submit_button("Continue", type="primary")
        if sent:
            run(resume_run, get_graph(), S.thread_id, edit)
            st.rerun()

# ---------------------------------------------------------------- result -----
else:
    r: Finished = S.result
    st.markdown(r.markdown)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download JSON", r.brief.model_dump_json(indent=2), "brief.json", "application/json")
    c2.download_button("Download Markdown", r.markdown, "brief.md", "text/markdown")
    if c3.button("Start a new brief"):
        S.result, S.thread_id = None, None
        st.rerun()
