"""The chat page of the multi-agent assistant. It calls the supervisor graph directly (no API).

Start the MCP server first:  uv run python -m src.mcp_server.server
Then, from the project root: uv run python -m streamlit run src/ui/app.py --server.address localhost
(`python -m` puts the project root on the path; a plain `streamlit run` does not find `src`. `localhost`: the page has no
login, and by default Streamlit is open to the whole network.)

Streamlit runs this file from top to bottom at every click. What must survive is in st.session_state.chat: one entry
per question, with the run's final State. A report waiting for its approval also has its run id in the page address
(?run=...), so it survives a page reload: the graph's checkpoint holds the rest.
"""
import asyncio

import groq
import httpx
import streamlit as st
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from src.agents import supervisor
from src.agents.state import Approval
from src.core.config import settings
from src.core.tracing import tracing_enabled
from src.ui.steps import AGENTS, notices, plain, resume_once, safe, steps, watch

SERVER_DOWN = ("The MCP server (the agents' search tools) could not be used: {error}\n\nStart it in another terminal, "
               "wait until it is ready, then ask again:\n```\nuv run python -m src.mcp_server.server\n```")
COLORS = {"high": "green", "medium": "orange", "low": "red"}
KINDS = {"document": "Documents", "sql": "Security database", "web": "Web pages"}


# --- Running the graph ---

def ask(question: str) -> None:
    """Run the supervisor and add the result to the chat. The steps are written on the page as they start."""
    history = [turn for e in chat if e["state"] and (turn := supervisor.turn(e["state"]))]
    entry = {"asked": question, "state": None, "calls": [], "proposal": None, "thread_id": "", "error": ""}
    with st.status("Starting", expanded=True) as status:
        def show(text: str) -> None:
            status.update(label=f"{text}…", expanded=True)  # else each update closes the box
            status.write(text)
        try:
            with watch(show) as entry["calls"]:
                state = asyncio.run(supervisor.run(question, history=history))
            keep(entry, state)
        except (groq.GroqError, OutputParserException) as e:  # the supervisor's own call: bad key, Groq down
            entry["error"] = f"The language model could not be reached: {plain(e)}"
        except (RuntimeError, httpx.HTTPError) as e:  # FastMCP could not connect; the server stopped during the run
            entry["error"] = SERVER_DOWN.format(error=plain(e))
        chat.append(entry)
    if entry["proposal"]:
        st.query_params["run"] = entry["thread_id"]


def keep(entry: dict, state: dict) -> None:
    waiting = state.get("__interrupt__")
    entry |= {"asked": state["asked"], "state": state, "thread_id": state["thread_id"],
              "proposal": waiting[0].value if waiting else None}


def decide(entry: dict, **decision) -> None:
    """Give the human's decision to the paused run."""
    entry["error"] = ""
    try:
        approval = Approval(**decision)
    except ValidationError as e:  # an edit with no text, or over save_report's limits
        entry["error"] = f"Not saved: {plain(e.errors()[0]['msg'])}"
        return
    result = resume_once(entry["thread_id"], approval)
    if not isinstance(result, str):
        keep(entry, result)
    elif entry["proposal"]:  # already decided in another tab; None: by the first click of a double click
        entry |= {"error": plain(result), "proposal": None}
    if not entry["proposal"]:
        st.query_params.clear()


# --- Showing it ---

def show_sources(state: dict) -> None:
    sources = state["final"].sources
    rows = {s.ref: text for f in state["findings"] for s, text in f.sources if s.kind == "sql"}
    for kind, title in KINDS.items():
        if group := [s for s in sources if s.kind == kind]:
            st.markdown(f"**{title}**")
        for s in group:
            if kind == "sql":
                with st.expander(f"[{s.n}] Query and rows"):
                    st.code(s.ref, language="sql")
                    st.code(rows[s.ref].removeprefix(s.ref).strip(), language=None)  # the text the agent read
            else:  # a web label already holds its date; the address is shown in full, so the site is visible
                st.markdown(rf"\[{s.n}\] {plain(s.label)}" + (f"  \n<{s.ref}>" if kind == "web" else ""))


def show_steps(entry: dict) -> None:
    with st.expander("How this answer was made"):
        st.markdown("\n".join(f"{n}. {line}" for n, line in enumerate(steps(entry["state"], entry["calls"]), 1)))


def show_answer(entry: dict) -> None:
    state, final = entry["state"], entry["state"]["final"]
    if state["question"] != state["asked"]:
        st.caption(f"Understood as: {plain(state['question'])}")
    if note := supervisor.saved_note(state):
        (st.success if state["saved"] else st.info)(plain(note))
    st.markdown(safe(final.answer))
    st.markdown(f":{COLORS[final.confidence]}-badge[Confidence: {final.confidence}]")
    if why := notices(state):
        st.warning("  \n".join(why))
    if final.stop_detail:
        with st.expander("Details of the checks"):
            st.text(final.stop_detail)
    show_sources(state)
    b = final.budget_used
    st.caption(f"Agents: {', '.join(AGENTS[a] for a in final.agents_used)} · Tools: {', '.join(final.tools_used) or 'none'}")
    st.caption(f"LLM calls {b.llm_calls}/{b.max_llm_calls} · tool calls {b.tool_calls}/{b.max_tool_calls} · tokens "
               f"{b.tokens:,}/{b.max_tokens:,} · {b.seconds:.0f} s of work + {b.rate_limit_wait_s:.0f} s waiting for "
               "rate limits" + (f" · {b.fallback_calls} call(s) moved to the larger model" if b.fallback_calls else ""))
    show_steps(entry)


def show_proposal(entry: dict) -> None:
    """The report waiting for a decision. Nothing is saved before a click."""
    shown, run = entry["proposal"], entry["thread_id"]
    st.warning("This report is waiting for your decision. Nothing is saved yet.")
    if shown["error"]:
        st.error(plain(shown["error"]))
    st.markdown(f"**Title:** {plain(shown['title'])}")
    with st.container(border=True):
        st.markdown(safe(shown["content"]))  # ends with its list of sources
    st.markdown(f":{COLORS[shown['confidence']]}-badge[Confidence: {shown['confidence']}]")
    for title, text in (("Claims the checks rejected", shown["rejected_claims"]), ("Notes", shown["notes"])):
        if text:
            with st.expander(title, expanded=True):
                st.text(text)
    if entry["state"]:  # None after a page reload: the checkpoint gives back only the proposal
        show_steps(entry)
    buttons = st.container(horizontal=True)
    if buttons.button("Approve and save", type="primary", key=f"approve-{run}"):
        decide(entry, decision="approve")
        st.rerun()
    if buttons.button("Reject", key=f"reject-{run}"):
        decide(entry, decision="reject")
        st.rerun()
    with st.expander("Edit before saving"), st.form(f"edit-{run}", border=False):
        title = st.text_input("Title", shown["title"], key=f"title-{run}")
        content = st.text_area("Report (Markdown)", shown["content"], height=400, key=f"content-{run}")
        st.caption("Your changes are not checked against the sources.")
        if st.form_submit_button("Save my version"):
            decide(entry, decision="edit", title=title, content=content)
            st.rerun()
    st.caption(f"Run id: {run}. This page's address reopens it.")


def show(entry: dict) -> None:
    if entry["asked"]:
        with st.chat_message("user"):
            st.markdown(safe(entry["asked"]))
    with st.chat_message("assistant"):
        if entry["error"]:
            st.error(entry["error"])
        if entry["proposal"]:
            show_proposal(entry)
        elif entry["state"] and entry["state"]["final"]:
            show_answer(entry)


def new_conversation() -> None:
    st.session_state.chat = []
    st.query_params.clear()


# --- The page ---

st.set_page_config(page_title="LLM Security Agents", page_icon="🛡️")
st.title("🛡️ LLM Security Agents")
st.caption("Answers about LLM security from documents, a security database and the web, with their sources. "
           "It can also write a short report, saved only if you approve it.")
if tracing_enabled(settings):
    st.caption("Your questions and the answers are sent to Langfuse, a tracing service. Do not type personal data.")
st.sidebar.button("New conversation", on_click=new_conversation)

chat = st.session_state.setdefault("chat", [])
if not chat and (run_id := st.query_params.get("run")):  # the page was reloaded while a report waited
    refused, proposal = asyncio.run(supervisor.pending(run_id))
    chat.append({"asked": "", "state": None, "calls": [], "proposal": proposal or None, "thread_id": run_id,
                 "error": plain(refused or "")})
    if refused:
        st.query_params.clear()

for past in chat:
    show(past)

waiting = bool(chat and chat[-1]["proposal"])
if not settings.groq_api_key:
    st.error("GROQ_API_KEY is not set: copy .env.example to .env, fill it in, then restart this page's server.")
if new := st.chat_input("Decide on the report first" if waiting else "Ask a question about LLM security",
                        disabled=waiting or not settings.groq_api_key, submit_mode="disable"):
    with st.chat_message("user"):
        st.markdown(safe(new))
    with st.chat_message("assistant"):
        ask(new)
    st.rerun()
