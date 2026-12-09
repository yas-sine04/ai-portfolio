"""Quels mots Whisper omet-il ? Alignement mot à mot (jiwer, après normalisation) sur les 16 réunions de test.

python scripts/analyse_suppressions.py [--model small]   →   reports/asr_test_suppressions.json
"""
import argparse
import collections
import json

import jiwer

from meeting import ami, metrics
from meeting.asr import Transcript
from meeting.config import REPORTS_DIR, TEST_MEETINGS
from meeting.eval_asr import cache_path

# acquiescements et interjections ; le normaliseur de Whisper écrit « oh » sous la forme « 0 »
BACKCHANNELS = {"yeah", "okay", "ok", "mm", "hmm", "mm-hmm", "right", "oh", "0", "yes", "uh", "um"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="small")
model = ap.parse_args().model
dele, nref, n_del, n = collections.Counter(), collections.Counter(), 0, 0
for m in TEST_MEETINGS:
    tr = Transcript.from_dict(json.loads(cache_path(model, m, False).read_text()))
    o = jiwer.process_words(metrics.normalize(ami.reference_text(m)), metrics.normalize(tr.text))
    ref = o.references[0]
    nref.update(ref)
    n += len(ref)
    for c in o.alignments[0]:
        if c.type == "delete":
            seg = ref[c.ref_start_idx:c.ref_end_idx]
            dele.update(seg)
            n_del += len(seg)
out = {"model": model, "n_ref_words": n, "n_deleted": n_del, "deletion_rate": n_del / n,
       "backchannel_share_of_deletions": sum(dele[w] for w in BACKCHANNELS) / n_del,
       "backchannel_share_of_reference": sum(nref[w] for w in BACKCHANNELS) / n,
       "top_deleted": [{"word": w, "deleted": k, "occurrences": nref[w], "deleted_frac": k / nref[w]}
                       for w, k in dele.most_common(20)]}
(REPORTS_DIR / f"asr_test_suppressions.json").write_text(json.dumps(out, indent=1))
print(f"suppressions {n_del}/{n} ({n_del / n:.3f}) ; acquiescements : {out['backchannel_share_of_deletions']:.1%} "
      f"des suppressions, {out['backchannel_share_of_reference']:.1%} des mots de référence")
for r in out["top_deleted"][:8]:
    print(f"  {r['word']:6s} {r['deleted']:5d} / {r['occurrences']:5d} ({r['deleted_frac']:.0%})")
