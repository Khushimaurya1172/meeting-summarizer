import streamlit as st
from groq import Groq
from pydantic import BaseModel
import json
from datetime import datetime, timedelta

st.set_page_config(page_title="Agentic Meeting Summarizer", page_icon="🎙️", layout="wide")

st.title("🎙️ Agentic Meeting Summarizer & Action Planner")
st.markdown("Upload a meeting recording or paste a transcript. The AI agent transcribes the audio, extracts action items, drafts a follow-up email, and generates a calendar invite.")

# Sidebar for API Key
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Groq API Key", type="password", help="Get a free key at console.groq.com")
    st.info("Uses Whisper-large-v3 for STT and Llama-3.3-70b for multi-step agentic extraction.")

# Structured Output Schema for Agent
class ActionItem(BaseModel):
    task: str
    owner: str
    deadline: str

class MeetingOutput(BaseModel):
    executive_summary: str
    key_decisions: list[str]
    action_items: list[ActionItem]
    follow_up_email: str
    calendar_event_title: str
    calendar_event_description: str

def generate_ics(title: str, description: str) -> str:
    start_time = (datetime.utcnow() + timedelta(days=1)).strftime("%Y%m%dT100000Z")
    end_time = (datetime.utcnow() + timedelta(days=1)).strftime("%Y%m%dT103000Z")
    ics_content = f"""BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//Agentic Meeting Summarizer//EN
BEGIN:VEVENT
DTSTART:{start_time}
DTEND:{end_time}
SUMMARY:{title}
DESCRIPTION:{description.replace(chr(10), ' ')}
END:VEVENT
END:VCALENDAR"""
    return ics_content

# Input Tabs
tab1, tab2 = st.tabs(["📁 Upload Audio", "📝 Paste Transcript"])
transcript_text = ""

with tab1:
    audio_file = st.file_uploader("Upload Meeting Audio (.mp3, .wav, .m4a)", type=["mp3", "wav", "m4a"])
    if audio_file and st.button("Transcribe & Run Agent", key="audio_btn"):
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
        else:
            client = Groq(api_key=api_key)
            with st.spinner("Step 1/2: Transcribing audio with Whisper..."):
                transcription = client.audio.transcriptions.create(
                    file=(audio_file.name, audio_file.read()),
                    model="whisper-large-v3",
                    response_format="text"
                )
                transcript_text = transcription
                st.session_state["transcript"] = transcript_text

with tab2:
    pasted_text = st.text_area("Paste meeting notes or transcript here:", height=180,
                               placeholder="Rohan: We need to finalize the API schema by Friday. Priya: I will share the Swagger docs tomorrow...")
    if st.button("Run Agent on Text", key="text_btn"):
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
        elif not pasted_text.strip():
            st.warning("Please enter some text first.")
        else:
            st.session_state["transcript"] = pasted_text

# Agentic Processing Step
if "transcript" in st.session_state and st.session_state["transcript"]:
    transcript = st.session_state["transcript"]
    with st.expander("View Raw Transcript", expanded=False):
        st.write(transcript)

    if api_key:
        client = Groq(api_key=api_key)
        with st.spinner("Step 2/2: Agent extracting action items, drafting email & calendar event..."):
            prompt = f"""
            Analyze the following meeting transcript and return a valid JSON object matching this exact schema:
            {{
                "executive_summary": "concise 3-sentence summary",
                "key_decisions": ["decision 1", "decision 2"],
                "action_items": [
                    {{"task": "specific task", "owner": "person name or Unassigned", "deadline": "mentioned deadline or TBD"}}
                ],
                "follow_up_email": "complete professional follow-up email summarizing the meeting and listing action items",
                "calendar_event_title": "Follow-up: [Meeting Topic]",
                "calendar_event_description": "Agenda covering pending action items"
            }}

            Transcript:
            {transcript}
            """
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are an autonomous meeting productivity agent. Output strictly valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                model="llama-3.3-70b-versatile",
                response_format={"type": "json_object"},
                temperature=0.2
            )

            result = json.loads(chat_completion.choices[0].message.content)

            st.divider()
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📌 Executive Summary")
                st.write(result.get("executive_summary", ""))

                st.subheader("✅ Key Decisions")
                for d in result.get("key_decisions", []):
                    st.markdown(f"- {d}")

                st.subheader("🎯 Extracted Action Items")
                st.table(result.get("action_items", []))

            with col2:
                st.subheader("✉️ Auto-Drafted Follow-Up Email")
                st.text_area("Ready to copy & send:", value=result.get("follow_up_email", ""), height=250)

                st.subheader("📅 Calendar Follow-Up Invite")
                ics_data = generate_ics(
                    result.get("calendar_event_title", "Meeting Follow-up"),
                    result.get("calendar_event_description", "")
                )
                st.download_button(
                    label="⬇️ Download Calendar Invite (.ics)",
                    data=ics_data,
                    file_name="followup_meeting.ics",
                    mime="text/calendar"
                )