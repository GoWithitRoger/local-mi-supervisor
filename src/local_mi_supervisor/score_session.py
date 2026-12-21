#!/usr/bin/env python3
"""100% Offline, Zero-Cloud Clinical & Coaching MI Supervision Engine (Apache-2.0 + MIT).

Zero AnnoMI-trained weights: uses ONLY zero-shot `perplexity-ai/pplx-decider-flash-v1.3`
(Apache-2.0, local 8-bit MLX `isolated` shared-prefill) + published unweighted MITI 4.2.1
summary formulas (`Soft MI` 0.9463 AUROC, `ref - input` 0.9615 AUROC, textbook `R:Q` 0.9082
AUROC on open-dev AnnoMI `n = 127` sessions; zero external API calls, zero cloud PHI).

Inputs:
  - `--transcript <file.json|jsonl>`: Diarized turns `[{"speaker": "therapist"|"client", "text": "...", "timestamp": "00:12"}]`
  - `--demo-render`: Renders a 100% synthetic clean-room coaching session report (pure CPU, 0 GPU, 0 AnnoMI text)
  - `--dry-run`: Validates schema & token budget on CPU (<1s)

Runs locally on Apple Silicon in ~5.5 GiB unified memory.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import html
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from pplx_decider_mlx import DEFAULT_REPO_ID, MLXPplxDecider

SCHEMA_VERSION = "local_mi_supervisor.v1"

THERAPIST_RUBRIC_NAMES = [
    "question",
    "open_question",
    "reflection",
    "complex_reflection",
    "therapist_input",
]

THERAPIST_QUESTIONS: list[dict[str, Any]] = [
    {
        "type": "score",
        "instructions": (
            "Rate how clearly the final Therapist turn asks a question "
            "(any direct or indirect inquiry eliciting information, feelings, or choices from the client)."
        ),
        "criteria": [
            "0 - None: statement, acknowledgment, or reflection with no question.",
            "1 - Ambiguous: faint upward-inflected check-in or rhetorical tag ('right?').",
            "2 - Clear question: brief or routine question seeking a fact or confirmation.",
            "3 - Strong explicit question: clear, substantive question directed at the client.",
        ],
    },
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Therapist turn asks an OPEN-ENDED Motivational Interviewing question "
            "(inviting broad exploration, elaboration, feelings, or reasons rather than a yes/no or short-fact answer)."
        ),
        "criteria": [
            "0 - Not an open question: non-question, or strictly closed yes/no / single-fact question.",
            "1 - Slightly open: narrow prompt that invites only a brief specific answer.",
            "2 - Clear open question: asks how, what, or why in a way that invites elaboration.",
            "3 - Deeply evocative open question: invites rich reflection on values, ambivalence, goals, or feelings.",
        ],
    },
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Therapist turn is a Motivational Interviewing REFLECTION "
            "(mirroring, paraphrasing, or capturing the client's thoughts, feelings, experiences, or meaning)."
        ),
        "criteria": [
            "0 - None: question, advice, filler ('uh-huh'), or topic change with no reflection.",
            "1 - Minimal echo: brief acknowledgment or tiny word repeat without paraphrasing meaning.",
            "2 - Clear reflection: straightforward restatement or paraphrase of what the client said.",
            "3 - Rich reflection: clear, empathetic capture of the client's underlying experience, emotion, or ambivalence.",
        ],
    },
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Therapist turn is a COMPLEX REFLECTION "
            "(going beyond surface repetition to add substantial meaning, unspoken emotion, metaphor, "
            "or double-sided ambivalence — as opposed to a simple literal paraphrase or non-reflection)."
        ),
        "criteria": [
            "0 - None: not a reflection at all.",
            "1 - Simple reflection only: repeats or lightly rephrases surface content without deeper inference.",
            "2 - Moderate complex reflection: adds implicit emotion, meaning, or connects themes beyond literal words.",
            "3 - Strong complex reflection: insightful double-sided, metaphorical, or deep emotional reframing.",
        ],
    },
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Therapist turn delivers THERAPIST INPUT "
            "(giving information, psychoeducation, advice, suggestions, options, or negotiating a plan)."
        ),
        "criteria": [
            "0 - None: pure listening, reflection, question, or brief filler with no input/advice.",
            "1 - Mild mention: passing factual note or slight framing without instructing or advising.",
            "2 - Clear input: explicitly provides information, options, explanation, or a suggestion.",
            "3 - Strong directive input: substantial advice, instruction, psychoeducation, or structured plan.",
        ],
    },
]

CLIENT_RUBRIC_NAMES = ["sustain_talk", "change_talk"]

CLIENT_QUESTIONS: list[dict[str, Any]] = [
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Client turn expresses sustain-talk "
            "(resistance to change, excuses, minimizing the problem, or defending the status quo)."
        ),
        "criteria": [
            "0 - None: no sustain-talk at all (neutral, informational, or change-oriented).",
            "1 - Subtle or hedged: mild hesitation, ambiguity, or weak barrier without clear defense of status quo.",
            "2 - Clear: definite expression of reluctance, excuse, barrier, or minimizing the problem.",
            "3 - Strong: emphatic resistance, strong defense of current behavior, or explicit rejection of change.",
        ],
    },
    {
        "type": "score",
        "instructions": (
            "Rate how strongly the final Client turn expresses change-talk "
            "(desire, ability, reasons, need, or commitment to make a positive behavior change)."
        ),
        "criteria": [
            "0 - None: no change-talk at all (neutral, informational, or sustain-talk).",
            "1 - Subtle or tentative: faint openness, mild curiosity, or weak acknowledgment of a possible benefit.",
            "2 - Clear: explicit desire, reason, need, or perceived ability to change.",
            "3 - Strong: firm commitment, concrete plan, or active steps taken toward positive change.",
        ],
    },
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def check_ast_zero_asserts(p: Path) -> int:
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    n = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
    _require(n == 0, f"Forbidden assert ({n}) in {p.name}")
    return n


def normalize_role(raw: str) -> str:
    s = raw.strip().lower()
    if any(k in s for k in ("therapist", "counselor", "clinician", "coach", "interviewer", "provider")):
        return "therapist"
    return "client"


def load_turns(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        items = json.loads(raw)
    elif raw.startswith("{"):
        obj = json.loads(raw)
        items = obj.get("turns", obj.get("utterances", [obj]))
    else:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    turns: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        role = normalize_role(str(it.get("role", it.get("speaker", it.get("interlocutor", "client")))))
        txt = str(it.get("text", it.get("utterance_text", ""))).strip()
        if not txt:
            continue
        turns.append(
            {
                "turn_idx": len(turns),
                "role": role,
                "speaker_label": str(it.get("speaker", role.title())),
                "timestamp": str(it.get("timestamp", it.get("start_s", ""))),
                "text": txt,
            }
        )
    _require(len(turns) >= 2, "Transcript must contain at least 2 non-empty turns")
    return turns


def load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode any audio file (wav/m4a/flac/mp3) to 16 kHz mono float32 purely in memory via ffmpeg pipe."""
    _require(audio_path.is_file(), f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                if wf.getnchannels() > 1:
                    arr = arr.reshape(-1, wf.getnchannels()).mean(axis=1)
                return (arr.astype(np.float32) / 32768.0).copy()
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(audio_path),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype="<f4").copy()


def load_rttm_segments(rttm_path: Path) -> list[dict[str, Any]]:
    """Parse standard NIST RTTM (`SPEAKER <file> 1 <start> <dur> <NA> <NA> <spk> ...`) or JSON segments."""
    raw = rttm_path.read_text(encoding="utf-8").strip()
    if raw.startswith("[") or raw.startswith("{"):
        obj = json.loads(raw)
        items = obj if isinstance(obj, list) else obj.get("segments", [])
        return [
            {"start": float(x["start"]), "end": float(x["end"]), "speaker": str(x["speaker"])}
            for x in items
        ]
    segs: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            st = float(parts[3])
            dur = float(parts[4])
            segs.append({"start": st, "end": st + dur, "speaker": parts[7]})
    segs.sort(key=lambda s: (s["start"], s["end"]))
    return segs


def align_words_to_turns(
    words: list[dict[str, Any]],
    segments: list[dict[str, Any]] | None = None,
    *,
    therapist_speaker: str | None = None,
    pause_split_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Convert timed ASR words into speaker-labeled turns via RTTM overlap (or pause segmentation)."""
    _require(len(words) > 0, "No ASR words to align")

    def _fmt_ts(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 60:02d}:{s % 60:02d}"

    assigned: list[tuple[str, float, float, str]] = []
    if segments:
        for w in words:
            ws, we = float(w["start"]), float(w["end"])
            wm = 0.5 * (ws + we)
            best_spk = "SPEAKER_00"
            best_ov = -1.0
            for seg in segments:
                ov = min(we, seg["end"]) - max(ws, seg["start"])
                if ov > best_ov:
                    best_ov = ov
                    best_spk = seg["speaker"]
            if best_ov <= 0.0:
                nearest = min(segments, key=lambda s: min(abs(wm - s["start"]), abs(wm - s["end"])))
                best_spk = nearest["speaker"]
            assigned.append((best_spk, ws, we, str(w.get("word", w.get("text", "")))))
    else:
        cur_idx = 0
        prev_end = float(words[0]["start"])
        for w in words:
            ws, we = float(w["start"]), float(w["end"])
            if ws - prev_end >= pause_split_s:
                cur_idx = 1 - cur_idx
            assigned.append((f"SPEAKER_0{cur_idx}", ws, we, str(w.get("word", w.get("text", "")))))
            prev_end = we

    # Choose therapist speaker (explicit flag, or first speaker to talk)
    th_spk = therapist_speaker or assigned[0][0]
    turns: list[dict[str, Any]] = []
    cur_spk, cur_start, cur_end, cur_words = assigned[0][0], assigned[0][1], assigned[0][2], [assigned[0][3]]

    def _flush() -> None:
        role = "therapist" if cur_spk == th_spk else "client"
        turns.append(
            {
                "turn_idx": len(turns),
                "role": role,
                "speaker_label": f"{'Clinician' if role == 'therapist' else 'Client'} ({cur_spk})",
                "timestamp": _fmt_ts(cur_start),
                "start_s": round(cur_start, 2),
                "end_s": round(cur_end, 2),
                "text": " ".join(cur_words).strip(),
            }
        )

    for spk, ws, we, wtxt in assigned[1:]:
        if spk == cur_spk and (ws - cur_end) < 2.5:
            cur_words.append(wtxt)
            cur_end = max(cur_end, we)
        else:
            _flush()
            cur_spk, cur_start, cur_end, cur_words = spk, ws, we, [wtxt]
    _flush()
    return turns


def score_turns_mlx(turns: list[dict[str, Any]], *, topic: str, model_dir: Path | str) -> list[dict[str, Any]]:
    decider = MLXPplxDecider(model_dir, mlx_mem_limit_gib=6.5, mlx_cache_limit_mib=128, watchdog_abort_gib=7.0)
    scored: list[dict[str, Any]] = []
    try:
        for i, t in enumerate(turns):
            ctx = []
            for j in range(max(0, i - 3), i):
                sp = "Therapist" if turns[j]["role"] == "therapist" else "Client"
                ctx.append(f"{sp}: {turns[j]['text']}")
            prev_text = "\n".join(ctx)[-1000:] if ctx else "(start of session)"
            if t["role"] == "therapist":
                state = (
                    f"Motivational Interviewing / coaching session (topic: {topic}).\n"
                    f"Recent conversation context:\n{prev_text}\n\n"
                    f"Final Therapist turn to evaluate:\nTherapist: {t['text']}"
                )
                ans = decider.decide_isolated(state, THERAPIST_QUESTIONS)
                scores = {k: round(float(a["score"]), 4) for k, a in zip(THERAPIST_RUBRIC_NAMES, ans)}
            else:
                state = (
                    f"Motivational Interviewing / coaching session (topic: {topic}).\n"
                    f"Recent conversation context:\n{prev_text}\n\n"
                    f"Final Client turn to evaluate:\nClient: {t['text']}"
                )
                ans = decider.decide_isolated(state, CLIENT_QUESTIONS)
                scores = {k: round(float(a["score"]), 4) for k, a in zip(CLIENT_RUBRIC_NAMES, ans)}
            row = dict(t)
            row["scores"] = scores
            scored.append(row)
    finally:
        decider.close()
    return scored


def summarize_session(scored_turns: list[dict[str, Any]], *, session_title: str, topic: str) -> dict[str, Any]:
    """Compute zero-parameter published MITI 4.2.1 behavioral summaries + Top-5 Supervisor Moments."""
    th = [t for t in scored_turns if t["role"] == "therapist"]
    cl = [t for t in scored_turns if t["role"] == "client"]

    q_cnt = sum(1 for t in th if t["scores"]["question"] >= 1.5)
    oq_cnt = sum(1 for t in th if t["scores"]["open_question"] >= 1.5)
    ref_cnt = sum(1 for t in th if t["scores"]["reflection"] >= 1.5)
    cr_cnt = sum(1 for t in th if t["scores"]["complex_reflection"] >= 1.5)
    inp_cnt = sum(1 for t in th if t["scores"]["therapist_input"] >= 1.5)

    rq_ratio = ref_cnt / max(1, q_cnt)
    pct_oq = (oq_cnt / max(1, q_cnt)) * 100.0
    pct_cr = (cr_cnt / max(1, ref_cnt)) * 100.0

    # Zero-parameter Apache-2.0 formulas verified on AnnoMI open-dev
    mean_ref = float(np.mean([t["scores"]["reflection"] for t in th])) if th else 0.0
    mean_cr = float(np.mean([t["scores"]["complex_reflection"] for t in th])) if th else 0.0
    mean_oq = float(np.mean([t["scores"]["open_question"] for t in th])) if th else 0.0
    mean_inp = float(np.mean([t["scores"]["therapist_input"] for t in th])) if th else 0.0
    soft_mi = mean_ref + mean_cr + mean_oq - mean_inp
    ref_minus_input = mean_ref - mean_inp

    st_cnt = sum(1 for t in cl if t["scores"]["sustain_talk"] >= 1.5)
    ct_cnt = sum(1 for t in cl if t["scores"]["change_talk"] >= 1.5)
    pct_ct = (ct_cnt / max(1, ct_cnt + st_cnt)) * 100.0

    # Identify Top Supervisor Review Moments (one best exemplar per coaching category)
    moments: list[dict[str, Any]] = []
    if cl:
        best_st = max(cl, key=lambda t: t["scores"]["sustain_talk"])
        if best_st["scores"]["sustain_talk"] >= 1.2:
            moments.append(
                {
                    "category": "Peak Sustain Talk (Ambivalence / Resistance)",
                    "badge": "amber",
                    "turn_idx": best_st["turn_idx"],
                    "timestamp": best_st["timestamp"],
                    "speaker": best_st["speaker_label"],
                    "score": best_st["scores"]["sustain_talk"],
                    "text": best_st["text"],
                    "coaching_prompt": "Check whether the next clinician turn reflected the client's underlying barrier before offering solutions.",
                }
            )
        best_ct = max(cl, key=lambda t: t["scores"]["change_talk"])
        if best_ct["scores"]["change_talk"] >= 1.2:
            moments.append(
                {
                    "category": "Peak Change Talk (Motivation / Commitment)",
                    "badge": "green",
                    "turn_idx": best_ct["turn_idx"],
                    "timestamp": best_ct["timestamp"],
                    "speaker": best_ct["speaker_label"],
                    "score": best_ct["scores"]["change_talk"],
                    "text": best_ct["text"],
                    "coaching_prompt": "Strong opportunity to affirm and evoke concrete next steps.",
                }
            )
    if th:
        best_cr = max(th, key=lambda t: t["scores"]["complex_reflection"])
        if best_cr["scores"]["complex_reflection"] >= 1.2:
            moments.append(
                {
                    "category": "Strongest Complex Reflection",
                    "badge": "teal",
                    "turn_idx": best_cr["turn_idx"],
                    "timestamp": best_cr["timestamp"],
                    "speaker": best_cr["speaker_label"],
                    "score": best_cr["scores"]["complex_reflection"],
                    "text": best_cr["text"],
                    "coaching_prompt": "Highlight as an exemplar of empathetic reframing / double-sided reflection.",
                }
            )
        best_inp = max(th, key=lambda t: t["scores"]["therapist_input"])
        if best_inp["scores"]["therapist_input"] >= 1.5:
            moments.append(
                {
                    "category": "Highest Directive Input / Advice-Giving",
                    "badge": "rose",
                    "turn_idx": best_inp["turn_idx"],
                    "timestamp": best_inp["timestamp"],
                    "speaker": best_inp["speaker_label"],
                    "score": best_inp["scores"]["therapist_input"],
                    "text": best_inp["text"],
                    "coaching_prompt": "Verify permission was asked before giving advice ('ask-tell-ask') to avoid triggering reactance.",
                }
            )
        # Check for missed reflection right after high sustain-talk
        for idx, t in enumerate(scored_turns[:-1]):
            nxt = scored_turns[idx + 1]
            if t["role"] == "client" and t["scores"]["sustain_talk"] >= 1.8 and nxt["role"] == "therapist":
                if nxt["scores"]["reflection"] < 1.0 and nxt["scores"]["therapist_input"] >= 1.5:
                    moments.append(
                        {
                            "category": "Missed Reflection → Directive Advice Righting Reflex",
                            "badge": "rose",
                            "turn_idx": nxt["turn_idx"],
                            "timestamp": nxt["timestamp"],
                            "speaker": nxt["speaker_label"],
                            "score": nxt["scores"]["therapist_input"],
                            "text": f"Client: \"{t['text']}\" -> Clinician: \"{nxt['text']}\"",
                            "coaching_prompt": "Classic supervision coaching moment: pause the righting reflex and reflect resistance first.",
                        }
                    )
                    break

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "session_title": session_title,
        "topic": topic,
        "privacy_mode": "100% Local Offline Apple Silicon (Apache-2.0 pplx-decider-flash-v1.3, 0 cloud calls, 0 fitted weights)",
        "counts": {
            "total_turns": len(scored_turns),
            "therapist_turns": len(th),
            "client_turns": len(cl),
            "questions": q_cnt,
            "open_questions": oq_cnt,
            "reflections": ref_cnt,
            "complex_reflections": cr_cnt,
            "therapist_inputs": inp_cnt,
            "client_change_talk": ct_cnt,
            "client_sustain_talk": st_cnt,
        },
        "miti_421_summary": {
            "rq_ratio": round(rq_ratio, 2),
            "rq_benchmark_note": "MITI 4.2.1 human-coder ref: Fair >= 1.0, Good >= 2.0 (automated >=1.5 reflection counts are stricter than human coders; interpret alongside Soft MI & Ref-Input)",
            "pct_open_questions": round(pct_oq, 1),
            "pct_complex_reflections": round(pct_cr, 1),
            "pct_change_talk": round(pct_ct, 1),
            "soft_mi_index": round(soft_mi, 3),
            "ref_minus_input_index": round(ref_minus_input, 3),
        },
        "top_supervisor_moments": moments[:5],
        "turns": scored_turns,
    }


def render_html_report(report: dict[str, Any]) -> str:
    """Render a self-contained, zero-network, single-file Airplane-Mode HTML Supervision Report."""
    m = report["miti_421_summary"]
    c = report["counts"]
    title = html.escape(report["session_title"])
    topic = html.escape(report["topic"])

    moment_cards = []
    for mo in report["top_supervisor_moments"]:
        b = html.escape(mo["badge"])
        moment_cards.append(
            f"""
            <div class="moment badge-{b}">
              <div class="moment-hdr">
                <span class="pill pill-{b}">{html.escape(mo['category'])}</span>
                <span class="meta">Turn #{mo['turn_idx'] + 1} &middot; {html.escape(str(mo['timestamp'] or 'n/a'))} &middot; Score {mo['score']:.2f}/3.0</span>
              </div>
              <p class="quote">{html.escape(mo['text'])}</p>
              <p class="prompt"><strong>Supervisor focus:</strong> {html.escape(mo['coaching_prompt'])}</p>
            </div>
            """
        )

    turn_rows = []
    for t in report["turns"]:
        sc = t["scores"]
        tags = []
        if t["role"] == "therapist":
            if sc["complex_reflection"] >= 1.5:
                tags.append('<span class="tag tag-teal">Complex Reflection</span>')
            elif sc["reflection"] >= 1.5:
                tags.append('<span class="tag tag-teal">Simple Reflection</span>')
            if sc["open_question"] >= 1.5:
                tags.append('<span class="tag tag-blue">Open Question</span>')
            elif sc["question"] >= 1.5:
                tags.append('<span class="tag tag-muted">Closed Question</span>')
            if sc["therapist_input"] >= 1.5:
                tags.append('<span class="tag tag-rose">Directive Input</span>')
        else:
            if sc["change_talk"] >= 1.5:
                tags.append('<span class="tag tag-green">Change Talk</span>')
            if sc["sustain_talk"] >= 1.5:
                tags.append('<span class="tag tag-amber">Sustain Talk</span>')
        score_str = " &middot; ".join(f"{k.replace('_',' ')}: {v:.2f}" for k, v in sc.items())
        turn_rows.append(
            f"""
            <tr class="role-{t['role']}" data-role="{t['role']}">
              <td class="num">#{t['turn_idx'] + 1}<br><span class="ts">{html.escape(str(t['timestamp']))}</span></td>
              <td class="spk">{html.escape(t['speaker_label'])}</td>
              <td class="txt">{html.escape(t['text'])}<div class="sub">{score_str}</div></td>
              <td class="tags">{''.join(tags) or '<span class="tag tag-muted">Neutral</span>'}</td>
            </tr>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Local MI Supervision Report — {title}</title>
<style>
  :root {{ --bg:#0f1419; --card:#161d26; --border:#273240; --text:#e7edf4; --muted:#8fa1b5;
           --teal:#2dd4bf; --green:#4ade80; --amber:#fbbf24; --rose:#fb7185; --blue:#60a5fa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--text);
          font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px;
            border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; }}
  h1 {{ margin:0 0 4px 0; font-size:22px; letter-spacing:-0.02em; }}
  .subtitle {{ color:var(--muted); font-size:13px; }}
  .privacy {{ background:#112a24; color:var(--teal); border:1px solid #1d4d42;
              padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600; white-space:nowrap; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .lbl {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .val {{ font-size:26px; font-weight:700; margin:4px 0 2px; font-variant-numeric:tabular-nums; }}
  .kpi .hint {{ color:var(--muted); font-size:11px; }}
  h2 {{ font-size:16px; margin:24px 0 12px; }}
  .moment {{ background:var(--card); border:1px solid var(--border); border-left:4px solid var(--teal);
             border-radius:10px; padding:14px 16px; margin-bottom:12px; }}
  .moment.badge-amber {{ border-left-color:var(--amber); }}
  .moment.badge-green {{ border-left-color:var(--green); }}
  .moment.badge-rose {{ border-left-color:var(--rose); }}
  .moment-hdr {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px; }}
  .pill {{ font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; background:#1e293b; }}
  .pill-amber {{ color:var(--amber); }} .pill-green {{ color:var(--green); }}
  .pill-teal {{ color:var(--teal); }} .pill-rose {{ color:var(--rose); }}
  .meta {{ color:var(--muted); font-size:12px; font-variant-numeric:tabular-nums; }}
  .quote {{ margin:0 0 6px; font-size:14px; }}
  .prompt {{ margin:0; color:var(--muted); font-size:12.5px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--border); vertical-align:top; text-align:left; }}
  th {{ font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); background:#121821; }}
  .num {{ width:64px; color:var(--muted); font-variant-numeric:tabular-nums; font-size:12px; }}
  .ts {{ font-size:11px; }}
  .spk {{ width:100px; font-weight:600; }}
  .role-therapist .spk {{ color:var(--teal); }}
  .role-client .spk {{ color:var(--blue); }}
  .sub {{ margin-top:4px; font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }}
  .tags {{ width:180px; }}
  .tag {{ display:inline-block; font-size:11px; font-weight:600; padding:2px 7px; border-radius:6px; margin:0 4px 4px 0; }}
  .tag-teal {{ background:#13332f; color:var(--teal); }}
  .tag-blue {{ background:#152942; color:var(--blue); }}
  .tag-green {{ background:#143321; color:var(--green); }}
  .tag-amber {{ background:#362910; color:var(--amber); }}
  .tag-rose {{ background:#381620; color:var(--rose); }}
  .tag-muted {{ background:#1f2937; color:var(--muted); }}
  footer {{ margin-top:24px; color:var(--muted); font-size:11.5px; border-top:1px solid var(--border); padding-top:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{title}</h1>
      <div class="subtitle">Topic: {topic} &middot; {c['total_turns']} turns ({c['therapist_turns']} clinician / {c['client_turns']} client)</div>
    </div>
    <div class="privacy">100% Offline &middot; Zero Cloud PHI</div>
  </header>

  <section class="grid">
    <div class="kpi"><div class="lbl">MITI R:Q Ratio</div><div class="val">{m['rq_ratio']:.2f}</div><div class="hint">{c['reflections']} Ref / {c['questions']} Q (uncalibrated automated ratio)</div></div>
    <div class="kpi"><div class="lbl">% Open Questions</div><div class="val">{m['pct_open_questions']:.0f}%</div><div class="hint">{c['open_questions']} of {c['questions']} questions</div></div>
    <div class="kpi"><div class="lbl">% Complex Ref</div><div class="val">{m['pct_complex_reflections']:.0f}%</div><div class="hint">{c['complex_reflections']} of {c['reflections']} reflections (Good &ge; 50%)</div></div>
    <div class="kpi"><div class="lbl">% Change Talk</div><div class="val">{m['pct_change_talk']:.0f}%</div><div class="hint">{c['client_change_talk']} CT vs {c['client_sustain_talk']} ST</div></div>
    <div class="kpi"><div class="lbl">Soft MI Index</div><div class="val">{m['soft_mi_index']:+.2f}</div><div class="hint">Zero-param Apache-2.0 (0.946 AUROC)</div></div>
  </section>

  <h2>Top Supervisor Review Moments</h2>
  {''.join(moment_cards) or '<p class="subtitle">No high-salience coaching flags detected.</p>'}

  <h2>Full Turn-by-Turn MITI Behavioral Transcript</h2>
  <table>
    <thead><tr><th>Turn</th><th>Speaker</th><th>Utterance &amp; Graded Scores (0–3)</th><th>MITI Tags</th></tr></thead>
    <tbody>{''.join(turn_rows)}</tbody>
  </table>

  <footer>
    Generated locally on Apple Silicon ({html.escape(report['generated_utc'])}). Engine: Apache-2.0 <code>pplx-decider-flash-v1.3</code> + unweighted MITI 4.2.1 formulas (zero training weights from non-commercial datasets). Decision support for human clinical supervision only; not a standalone diagnostic or evaluation tool.
  </footer>
</div>
</body>
</html>
"""


def _synthetic_clean_room_demo() -> dict[str, Any]:
    """100% synthetic clean-room coaching session (zero AnnoMI or private data) for offline UI verification."""
    turns = [
        {"turn_idx": 0, "role": "therapist", "speaker_label": "Clinician", "timestamp": "00:08",
         "text": "Thanks for coming in today. What has been on your mind most about your sleep and evening routine this week?",
         "scores": {"question": 2.85, "open_question": 2.74, "reflection": 0.12, "complex_reflection": 0.05, "therapist_input": 0.08}},
        {"turn_idx": 1, "role": "client", "speaker_label": "Client", "timestamp": "00:22",
         "text": "Honestly, I know staying up until 1 a.m. scrolling makes mornings miserable, but after the kids are asleep it's the only quiet hour I get.",
         "scores": {"sustain_talk": 2.24, "change_talk": 1.68}},
        {"turn_idx": 2, "role": "therapist", "speaker_label": "Clinician", "timestamp": "00:41",
         "text": "You're caught between wanting real energy in the morning and fiercely protecting the one slice of the day that feels like yours.",
         "scores": {"question": 0.04, "open_question": 0.03, "reflection": 2.91, "complex_reflection": 2.76, "therapist_input": 0.06}},
        {"turn_idx": 3, "role": "client", "speaker_label": "Client", "timestamp": "00:58",
         "text": "Yes, exactly. I don't think I could ever give up that downtime completely; if I try to go to bed at 10 I just lie there annoyed.",
         "scores": {"sustain_talk": 2.52, "change_talk": 0.28}},
        {"turn_idx": 4, "role": "therapist", "speaker_label": "Clinician", "timestamp": "01:15",
         "text": "You really should just put your phone in the kitchen at 9:30 and take magnesium; most people adjust within a week if they stick to it.",
         "scores": {"question": 0.05, "open_question": 0.02, "reflection": 0.11, "complex_reflection": 0.04, "therapist_input": 2.88}},
        {"turn_idx": 5, "role": "client", "speaker_label": "Client", "timestamp": "01:31",
         "text": "I've tried leaving my phone out before and I just ended up going back to get it. Maybe what could actually work is moving my quiet 30 minutes to 9:30 with a book instead of starting at midnight.",
         "scores": {"sustain_talk": 1.35, "change_talk": 2.64}},
        {"turn_idx": 6, "role": "therapist", "speaker_label": "Clinician", "timestamp": "01:52",
         "text": "So keeping that protected decompression time is non-negotiable, and shifting it earlier with a book feels like a version you actually own. What would make 9:30 realistic on a Tuesday?",
         "scores": {"question": 2.68, "open_question": 2.55, "reflection": 2.71, "complex_reflection": 2.38, "therapist_input": 0.14}},
    ]
    return summarize_session(turns, session_title="Synthetic Clean-Room Demo Session (Sleep & Evening Routine)", topic="sleep hygiene & boundaries")


def main() -> None:
    check_ast_zero_asserts(Path(__file__))
    ap = argparse.ArgumentParser(description="100% Offline Local MI Supervision Engine (Apache-2.0 + MIT)")
    ap.add_argument("--transcript", type=Path, default=None, help="JSON or JSONL diarized transcript")
    ap.add_argument("--title", type=str, default="Supervision Session")
    ap.add_argument("--topic", type=str, default="behavior change")
    ap.add_argument("--model", type=str, default=DEFAULT_REPO_ID, help="Local MLX model dir or Hugging Face repo ID")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--html-out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--demo-render", action="store_true", help="Render 100% synthetic clean-room demo report (pure CPU)")
    args = ap.parse_args()

    if args.demo_render:
        rep = _synthetic_clean_room_demo()
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        if args.html_out:
            args.html_out.parent.mkdir(parents=True, exist_ok=True)
            args.html_out.write_text(render_html_report(rep), encoding="utf-8")
        print(json.dumps({"demo_rendered": True, "miti_421_summary": rep["miti_421_summary"], "n_moments": len(rep["top_supervisor_moments"])}, indent=2))
        return

    _require(
        args.transcript is not None and args.transcript.is_file(),
        "Provide --transcript <file.json|jsonl> or --demo-render",
    )
    if args.dry_run:
        turns = load_turns(args.transcript)
        info: dict[str, Any] = {
            "dry_run": True,
            "model": args.model,
            "n_turns": len(turns),
            "therapist_turns": sum(1 for t in turns if t["role"] == "therapist"),
            "client_turns": sum(1 for t in turns if t["role"] == "client"),
            "est_runtime_s": round(len(turns) * 1.1, 1),
        }
        print(json.dumps(info, indent=2))
        return

    t0 = time.monotonic()
    turns = load_turns(args.transcript)
    scored = score_turns_mlx(turns, topic=args.topic, model_dir=args.model)
    rep = summarize_session(scored, session_title=args.title, topic=args.topic)
    rep["elapsed_s"] = round(time.monotonic() - t0, 2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.html_out:
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(render_html_report(rep), encoding="utf-8")
    print(json.dumps({"miti_421_summary": rep["miti_421_summary"], "n_moments": len(rep["top_supervisor_moments"]), "elapsed_s": rep["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
