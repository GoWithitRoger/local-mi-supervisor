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

## Open-Development Benchmark (`AnnoMI`, 127 Sessions)

Evaluated with zero fitted parameters (no AnnoMI data or weights are included in this repo; AnnoMI's upstream repository license is unconfirmed) across 127 audio-verified AnnoMI counseling sessions (`105` High-MI, `22` Low-MI, `113` unique videos):

| Summary Metric (Unweighted) | High-MI vs Low-MI AUROC [95% CI] | 5-Fold Video-Grouped OOF Brier |
|---|---:|---:|
| `soft_mi_index` | `0.9463` `[0.8940, 0.9883]` | `0.0609` `[0.0329, 0.0930]` |
| `ref_minus_input_index` | `0.9615` `[0.9232, 0.9876]` | `0.0655` `[0.0364, 0.0995]` |
| `rq_ratio` | `0.9082` `[0.8216, 0.9696]` | `0.0875` `[0.0602, 0.1206]` |

The `Missed Reflection -> Directive Advice` flag fired in `40.9%` (`9/22`) of Low-MI sessions vs `2.9%` (`3/105`) of High-MI sessions on that open-development set.

## Tests

Pure CPU, no model download required:

```bash
uv run --extra dev pytest
```

## Limitations & Important Disclaimers

- **Research and supervision-prep prototype only:** Not validated against human MITI coders in a live clinic, and not a medical device or clinical grading system.
- **Reflection count strictness:** Automated `>= 1.5` reflection counts from zero-shot `pplx-v1.3` are systematically stricter than human MITI 4.2.1 coders. Do not apply textbook human `R:Q >= 1.0 / 2.0` proficiency cutoffs directly to raw `rq_ratio` outputs without external calibration.
- **Weak standalone sub-ratios:** `% Complex Reflections` (`0.4844` AUROC) and `% Open Questions` (`0.6398` AUROC) did not separate High-MI vs Low-MI cleanly on AnnoMI.

## License

Apache License 2.0.
