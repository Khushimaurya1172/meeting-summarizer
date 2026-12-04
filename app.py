import streamlit as st
import requests
from pydantic import BaseModel, Field
import base64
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
    st.info("Pipeline: FFmpeg → Gemini REST Audio Transcription → 2-Step Action Agent")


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


def call_gemini_rest(key: str, parts: list[dict], json_mode: bool = False) -> str:
    clean_key = key.strip()
    models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_error = None

    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": clean_key, "Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.2},
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Empty response from Gemini API: {data}")
            text_parts = [
                p.get("text", "")
                for p in candidates[0].get("content", {}).get("parts", [])
                if "text" in p
            ]
            return "\n".join(text_parts).strip()
        except requests.HTTPError as err:
            status = err.response.status_code if err.response is not None else "unknown"
            detail = err.response.text[:300] if err.response is not None else str(err)
            last_error = f"HTTP {status} on {model}: {detail}"
            if status in (404, 429, 500, 503):
                continue
            raise RuntimeError(last_error) from err

    raise RuntimeError(f"Gemini request failed: {last_error}")


def transcribe_audio_rest(key: str, audio_bytes: bytes, mime_type: str) -> str:
    if not audio_bytes:
        raise ValueError("Extracted audio is empty.")
    safe_mime = mime_type if mime_type and mime_type.startswith("audio/") else "audio/mp3"
    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    parts = [
        {"inlineData": {"mimeType": safe_mime, "data": b64_audio}},
        {"text": "Transcribe this meeting recording accurately into plain text."},
    ]
    return call_gemini_rest(key, parts, json_mode=False)


def run_meeting_agent_rest(key: str, transcript: str) -> AgentResult:
    step1_prompt = f"""
    Extract a concise executive summary, key decisions, and action items (task, owner, deadline) from this transcript.
    Return strictly valid JSON with keys: executive_summary, key_decisions (list of strings), action_items (list of objects with task, owner, deadline).

    Transcript:
    {transcript}
    """
    raw1 = call_gemini_rest(key, [{"text": step1_prompt}], json_mode=True)
    draft = json.loads(raw1)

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
    raw2 = call_gemini_rest(key, [{"text": step2_prompt}], json_mode=True)
    return AgentResult(**json.loads(raw2))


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
            try:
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
                    st.session_state["transcript"] = transcribe_audio_rest(api_key, audio_bytes, mime_type)
            except Exception as exc:
                st.error(f"Processing failed: {exc}")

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
        try:
            with st.spinner("Running 2-step AI agent..."):
                result = run_meeting_agent_rest(api_key, transcript)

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
        except Exception as exc:
            st.error(f"Agent execution failed: {exc}")