"""Prépare les données : audio des réunions de dev et de test en FLAC, références JSON.

python -m meeting.prepare
"""
from __future__ import annotations

import json

from . import ami
from .config import DEV_MEETINGS, REF_DIR, TEST_MEETINGS


def main() -> None:
    meetings = DEV_MEETINGS + TEST_MEETINGS
    ami.extract_audio(meetings)
    ami.save_references(meetings, REF_DIR)
    stats = {}
    for m in meetings:
        x = ami.load_audio(m)
        d = ami.reference_diarization(m)
        stats[m] = {"split": "dev" if m in DEV_MEETINGS else "test", "duree_min": round(len(x) / 16000 / 60, 2),
                    "mots": len(ami.reference_text(m).split()), "locuteurs": len({s for *_, s in d}),
                    "parole_min": round(sum(e - s for s, e, _ in d) / 60, 2), "resume_humain": ami.has_summary(m)}
        print(m, stats[m])
    (REF_DIR / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
