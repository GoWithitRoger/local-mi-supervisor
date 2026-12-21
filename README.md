# local-mi-supervisor

Offline Apple Silicon CLI for Motivational Interviewing (MI) session review, built on [`pplx-decider-mlx`](https://github.com/GoWithitRoger/pplx-decider-mlx) (`Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit`, Apache-2.0).

Takes a diarized clinician/client transcript JSON or JSONL file, scores every turn locally with zero cloud calls (~`5.5 GiB` unified memory), and outputs a JSON summary plus a self-contained offline HTML review report.

## What It Does (Example)

**Input (`session.jsonl`):**

```json
{"speaker": "therapist", "timestamp": "00:05", "text": "What has been on your mind most about your evening routine this week?"}
{"speaker": "client", "timestamp": "00:22", "text": "I know staying up until 1 a.m. makes mornings rough, but after the kids sleep it's my only quiet hour."}
{"speaker": "therapist", "timestamp": "00:41", "text": "You're caught between wanting energy in the morning and protecting the one slice of the day that feels like yours."}
{"speaker": "client", "timestamp": "00:58", "text": "Yes, if I try to go to bed at 10 I just lie there annoyed."}
{"speaker": "therapist", "timestamp": "01:15", "text": "You should just leave your phone in the kitchen at 9:30 and take magnesium."}
```

**Output (`report.html` + `report.json`):**

- Turn-by-turn 0-3 MITI-style scores (`question`, `open_question`, `reflection`, `complex_reflection`, `therapist_input` for clinician turns; `sustain_talk`, `change_talk` for client turns).
- Unweighted session summary ratios (`Soft MI Index`, `Reflections - Directive Input`, `R:Q` ratio, `% Change Talk`).
- Automatic **Top-5 Supervisor Review Moments**, including **Missed Reflection -> Directive Advice ("Righting Reflex")** flags (catching turn `01:15` above where the clinician jumps straight to directive advice right after client sustain talk).

## Quickstart (`uv`)

Generate a synthetic sample HTML report on pure CPU (no model download required):

```bash
uv run --with git+https://github.com/GoWithitRoger/local-mi-supervisor \
  local-mi-supervisor --demo-render --html-out demo_report.html
```

Score a real diarized transcript locally on Apple Silicon:

```bash
uv run --with git+https://github.com/GoWithitRoger/local-mi-supervisor \
  local-mi-supervisor \
  --transcript path/to/session.jsonl \
  --title "Practice Session 01" \
  --json-out report.json \
  --html-out report.html
```

## Tests

Pure CPU, no model download required:

```bash
uv run --extra dev pytest
```

## Limitations & Important Disclaimers

- **Research and supervision-prep prototype only:** No benchmark results are published for this tool. Not validated against human MITI coders in a live clinic, and not a medical device or clinical grading system.
- **Reflection count strictness:** Automated `>= 1.5` reflection counts from zero-shot `pplx-v1.3` are systematically stricter than human MITI 4.2.1 coders. Do not apply textbook human `R:Q >= 1.0 / 2.0` proficiency cutoffs directly to raw `rq_ratio` outputs without external calibration.

## License

Apache License 2.0.
