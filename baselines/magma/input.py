"""Map method-visible history to MAGMA's session/turn interface."""
from collections import OrderedDict
from datetime import datetime, timedelta
import re
from types import SimpleNamespace


def build_sample(payload):
    sessions = OrderedDict()
    is_locomo = "locomo" in payload["dataset"].lower()
    speakers = []
    for index, message in enumerate(payload["history"], 1):
        meta = message.get("metadata", {})
        text = str(message["content"])
        trajectory = re.match(r"^\[trajectory_id=([^\s\]]+)", text) if not is_locomo else None
        key = str(meta.get("session_id") or meta.get("trajectory_id") or
                  (trajectory.group(1) if trajectory else "history"))
        if key not in sessions:
            number = len(sessions) + 1
            date = meta.get("session_date", "")
            if not date:
                # V2 has ordered trajectories rather than timestamped conversations.
                # This is a logical coordinate, not an asserted real-world date.
                date = (datetime(2000, 1, 1) + timedelta(days=number * 100)).strftime("%Y-%m-%d")
            sessions[key] = SimpleNamespace(session_id=number, date_time=date, turns=[])
        session = sessions[key]
        speaker = str(meta.get("speaker") or message.get("role", "user"))
        if speaker not in speakers:
            speakers.append(speaker)
        if is_locomo and text.startswith("[") and "\n" in text:
            text = text.split("\n", 1)[1]
        session.turns.append(SimpleNamespace(
            speaker=speaker, text=text, dia_id=f"D{session.session_id}:{len(session.turns)+1}",
        ))
    return SimpleNamespace(
        conversation=SimpleNamespace(
            speaker_a=speakers[0] if speakers else "user",
            speaker_b=speakers[1] if len(speakers)>1 else "assistant",
            sessions={s.session_id: s for s in sessions.values()},
        ),
        session_summary={},  # Never use annotated summaries or evaluation facts.
    )
