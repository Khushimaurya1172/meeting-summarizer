import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import json
import os
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="Agentic Meeting Summarizer", page_icon="🎙️", layout="wide")

st.title("🎙️ Agentic Meeting Summarizer & Action Planner")
st.markdown(
    "Upload a meeting audio/video recording or paste a transcript. Video is auto-converted to audio, transcribed, and processed by an AI agent to extract action items, draft a follow-up email, and create a calendar invite."
)

default_key = ""
try:
    default_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    default_key = ""

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Enter Gemini API Key",
        value=default_key,
        type="password",
        help="Get a key at aistudio.google.com",
    )
    st.info("Pipeline: FFmpeg → Gemini Audio Transcription → 2-Step Action Agent")


class ActionItem(BaseModel):
    task: str
    owner: str = Field(default="Team Lead")
    deadline: str = Field(default="Next 48 Hours")


class AgentResult(BaseModel):
    executive_summary: str
    key_decisions: list[str]
    action_items: list[ActionItem]
    agent_audit_note: str
    follow_up_email: str
    calendar_event_title: str
    calendar_event_description: str


def extract_audio_from_video(video_bytes: bytes, suffix: str) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
        temp_video.write(video_bytes)
        temp_video_path = temp_video.name

    temp_audio_path = temp_video_path + ".mp3"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                temp_video_path,
                "-vn",
                "-acodec",
                "libmp3lame",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "64k",
                temp_audio_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(temp_audio_path, "rb") as f:
            return f.read()
    finally:
        for path in (temp_video_path, temp_audio_path):
            if os.path.exists(path):
                os.remove(path)


def generate_ics(title: str, description: str) -> str:
    now_utc = datetime.now(timezone.utc)
    start_time = (now_utc + timedelta(days=1)).strftime("%Y%m%dT100000Z")
    end_time = (now_utc + timedelta(days=1)).strftime("%Y%m%dT103000Z")
    clean_desc = description.replace("\n", " ").replace("\r", " ")
    return f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Agentic Meeting Summarizer//EN
BEGIN:VEVENT
DTSTART:{start_time}
DTEND:{end_time}
SUMMARY:{title}
DESCRIPTION:{clean_desc}
END:VEVENT
END:VCALENDAR"""


def transcribe_audio_with_gemini(client: genai.Client, audio_bytes: bytes, mime_type: str) -> str:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            "Transcribe this meeting recording accurately into plain text.",
        ],
    )
    return (response.text or "").strip()


def run_meeting_agent(client: genai.Client, transcript: str) -> AgentResult:
    step1_prompt = f"""
    Extract a concise executive summary, key decisions, and action items (task, owner, deadline) from this transcript.
    Return strictly valid JSON with keys: executive_summary, key_decisions (list of strings), action_items (list of objects with task, owner, deadline).

    Transcript:
    {transcript}
    """
    resp1 = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=step1_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
    )
    draft = json.loads(resp1.text)

    step2_prompt = f"""
    Review the extracted meeting data below. Act as an autonomous follow-up agent:
    1. If any action item lacks a clear owner or deadline, fill in a sensible owner/deadline and note that fix in 'agent_audit_note'.
    2. Write a clear, ready-to-send 'follow_up_email' covering summary, key decisions, and action items.
    3. Create 'calendar_event_title' and 'calendar_event_description' for the follow-up sync.

    Return strictly valid JSON matching this schema:
    {{
        "executive_summary": "string",
        "key_decisions": ["string"],
        "action_items": [{{"task": "string", "owner": "string", "deadline": "string"}}],
        "agent_audit_note": "string",
        "follow_up_email": "string",
        "calendar_event_title": "string",
        "calendar_event_description": "string"
    }}

    Extracted Data:
    {json.dumps(draft)}
    """
    resp2 = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=step2_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
    )
    return AgentResult(**json.loads(resp2.text))


tab1, tab2 = st.tabs(["🎬 Upload Audio / Video", "📝 Paste Transcript"])
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

with tab1:
    media_file = st.file_uploader(
        "Upload Audio or Video (.mp3, .wav, .m4a, .mp4, .mov, .mkv, .webm)",
        type=["mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm", "avi"],
    )
    if media_file and st.button("Process & Run Agent", key="media_btn"):
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar or add GEMINI_API_KEY in Secrets.")
        else:
            client = genai.Client(api_key=api_key)
            file_ext = os.path.splitext(media_file.name)[1].lower()
            raw_bytes = media_file.read()

            if file_ext in VIDEO_EXTENSIONS:
                with st.spinner("Converting video to audio (FFmpeg)..."):
                    audio_bytes = extract_audio_from_video(raw_bytes, file_ext)
                    mime_type = "audio/mp3"
            else:
                audio_bytes = raw_bytes
                mime_type = media_file.type or "audio/mp3"

            with st.spinner("Transcribing audio with Gemini..."):
                st.session_state["transcript"] = transcribe_audio_with_gemini(client, audio_bytes, mime_type)

with tab2:
    pasted_text = st.text_area(
        "Paste meeting transcript here:",
        height=160,
        placeholder="Rohan: Let's launch the beta on Monday. Priya: I'll test login flows today.",
    )
    if st.button("Run Agent on Transcript", key="text_btn"):
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar or add GEMINI_API_KEY in Secrets.")
        elif not pasted_text.strip():
            st.warning("Please paste a transcript first.")
        else:
            st.session_state["transcript"] = pasted_text

if "transcript" in st.session_state and st.session_state["transcript"]:
    transcript = st.session_state["transcript"]
    with st.expander("View Transcript", expanded=False):
        st.write(transcript)

    if api_key:
        client = genai.Client(api_key=api_key)
        with st.spinner("Running 2-step AI agent..."):
            result = run_meeting_agent(client, transcript)

        st.divider()
        st.info(f"🤖 **Agent Audit:** {result.agent_audit_note}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📌 Executive Summary")
            st.write(result.executive_summary)

            st.subheader("✅ Key Decisions")
            for item in result.key_decisions:
                st.markdown(f"- {item}")

            st.subheader("🎯 Action Items")
            if result.action_items:
                st.table([a.model_dump() for a in result.action_items])

        with col2:
            st.subheader("✉️ Follow-Up Email Draft")
            st.text_area("Copy & send:", value=result.follow_up_email, height=230)

            st.subheader("📅 Calendar Invite (.ics)")
            ics_payload = generate_ics(result.calendar_event_title, result.calendar_event_description)
            st.download_button(
                label="⬇️ Download Calendar Invite",
                data=ics_payload,
                file_name="meeting_followup.ics",
                mime="text/calendar",
            )