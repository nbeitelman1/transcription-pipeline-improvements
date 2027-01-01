# Transcription Pipeline Improvements — Research Report

**Research date:** December 13, 2026. **Baseline under study:** Colab Free T4, WhisperX 3.8.6, `large-v3`, pyannote diarization, wav2vec2 word alignment, 45-minute chunking with resume cache, ECAPA-TDNN voice-matching (cosine 0.55), overlap flagging, music identification on non-speech regions. ~9–10 min cold setup every run, ~11× real-time transcription once warm, 92-minute file = 26 min wall-clock, 3h12m file = 40+ min, 10–20 h audio/week, no headless trigger.

**Workload description (method, not content):** long conversational recordings, WAV mono 16 kHz, 30 min to 3.5 hours each, conversational English, 2–4 speakers, real-world noise (vehicles, restaurants, outdoors, television in background). No audio or transcript content is reproduced in this report; all findings are about engines, settings, and architecture.

**Confidence key:** Most pricing/benchmark figures are `index` (search-index readings of the cited pages, many dated Nov–Dec 2026). Three pages were fetched in full: OpenTranscribe pipeline docs, the official google-colab-cli repo, and fal.ai's Whisper API docs — marked `page fetch`. **Modelled estimates** (wall-clock/cost for the workload above) are labelled ESTIMATE and are arithmetic on the cited benchmarks plus the baseline, not measurements.

---

## Summary

1. **ASR is not the bottleneck — alignment is, then diarization.** On the only published stage-by-stage breakdown of a WhisperX pipeline on a long file found, wav2vec2 alignment took **55%** of total time and diarization **27%**, ASR only **11%**. Dropping alignment (using faster-whisper's native DTW word timestamps) cut total time 2.1–2.3× with speaker-assignment accuracy 95.2% vs ~96%.
2. **large-v3-turbo is the cheapest big ASR win:** ~2.3–2.7× faster than large-v3 in faster-whisper benchmarks at a WER cost of ~0.2 points on meeting-like AMI (16.13% vs 15.95%) and ~0.2 points on long-form audio (13.4% vs 13.2%). distil-large-v3 is faster still but measurably worse on long-form (11.6% vs turbo's 10.25% OOD long-form WER) and English-only.
3. **The cold start and the babysitting are solvable inside Colab itself:** Google shipped an **official Colab CLI** in 2026 (`colab run --gpu …`, Drive mount, headless execution, explicitly built for "headless automation and AI agent integrations"). But the FAQ still restricts remote-control/UI-bypass on *free* runtimes without a compute-unit balance — so the legitimate headless Colab path is Colab Pro ($9.99/mo).
4. **At 10–20 h/week, every credible replacement is cheap in dollars** — hosted APIs $2–5/week, serverless GPU ~$0–5/month after a $30/mo starter credit, Colab Pro $9.99/mo flat. The decision is therefore about **privacy, enrolled-speaker ID, and maintenance**, not price.
5. **Recommended architecture: serverless GPU (L4/A10 class) running the optimized pipeline itself** (faster-whisper/WhisperX-minus-alignment + pyannote community-1 + ECAPA/music-ID post-steps), triggered by a cron poller or a Drive watcher. It kills both the cold start (prebuilt image, weights in a volume) and the UI babysitting, keeps voiceprints and audio out of third-party model-improvement programmes, and costs effectively $0–5/mo at this volume. Hosted APIs are the credible zero-GPU-code alternative and are worth a 2–3-file A/B test, but none of them replaces enrolled-voiceprint identification.

---

## Findings

### 1. Faster ASR on the same GPU

**WhisperX already *is* faster-whisper.** WhisperX's ASR layer is faster-whisper (CTranslate2) with VAD cut-and-merge and batching; the project's headline is "70× realtime with large-v2" on a suitable GPU — alignment and diarization are *on top of* that figure.

- Source: https://github.com/m-bain/whisperX — read 2026-12-13, `index`.

**faster-whisper's own benchmark (large-v2, RTX 3070 Ti 8 GB, CUDA 12.4, beam 5, 13 min audio)** — the canonical batch/compute-type evidence:

| Config | Time | VRAM |
|---|---|---|
| openai/whisper fp16 | 143 s | 4,708 MB |
| faster-whisper fp16 | 63 s | 4,525 MB |
| faster-whisper fp16, batch_size=8 | **17 s** | 6,090 MB |
| faster-whisper int8 | 59 s | 2,926 MB |
| faster-whisper int8, batch_size=8 | **16 s** | 4,500 MB |

Takeaways: **batching is the lever (≈3.7×); int8 by itself buys almost no speed on GPU (≈6%) — it buys memory**, which is what lets batch size rise on a 16 GB T4. `int8_float16` is the sensible T4 setting if float16 plus the chosen batch OOMs; otherwise float16 at the largest batch that fits.

- Source: https://pypi.org/project/faster-whisper/1.1.0/ — read 2026-12-13, `index`. Corroborated by https://deepwiki.com/SYSTRAN/faster-whisper/6.3-performance-optimization (compute-type table: int8_float16 ≈2.1× vs fp32, int8 ≈35% of fp32 memory), `index`.

**insanely-fast-whisper (HF Transformers + FlashAttention-2/BetterTransformer)** has the only benchmark actually run on a **free Colab T4** found: 150 min of audio in **5m02s** (fp16, batch 24, BetterTransformer) vs **9m23s** for faster-whisper fp16 beam=1 on the same setup, and 3m16s with distil-whisper. But: it is a bare transcriber (no diarization/alignment — both must be re-attached), and it has had **no release since May 2024 (0.0.15)**, described on PyPI as community-maintained only. Not worth an engine swap for ~1.5–2× on ASR alone when ASR is ~11% of pipeline time (see §2).

- Sources: https://pypi.org/project/insanely-fast-whisper/0.0.2/ and https://ete.ua/en/faster-whisper-whisperx-chy-whisper-cpp-rushii-dlia-gpu/ — read 2026-12-13, `index`.

**large-v3-turbo vs large-v3 vs distil-large-v3:**

- faster-whisper community benchmark (13-min file): turbo fp16 **19.2 s, WER 1.92%** (LibriSpeech clean) vs large-v3 fp16 52.0 s; distil-large-v3 fp16 26.1 s, WER 2.39%. Long-form: turbo **129.5× RT, WER 13.40%** vs large-v3 **55.3× RT, WER 13.20%** vs distil-large-v3 142.9× RT, WER 15.00%.
  - Source: https://github.com/SYSTRAN/faster-whisper/issues/1030 — read 2026-12-13, `index`.
- Distil-Whisper model-card suite (Open ASR Leaderboard method): short-form OOD WER large-v3 **7.12%**, turbo **7.30%**, distil-large-v3 **7.53%**; long-form OOD turbo **10.25%**, distil-large-v3 **11.6%**, distil-large-v3.5 11.39%. On **AMI (meetings — closest public set to this use case): large-v3 15.95%, turbo 16.13%**.
  - Source: https://huggingface.co/ctranslate2-4you/whisper-distil-large-v3.5-ct2-float32 — read 2026-12-13, `index`.
- OpenAI's own relative-speed figure for turbo is ~8× large on an A100 (short-form, vendor figure); on NVIDIA GPUs via faster-whisper the measured gap narrows to ~2.3–2.7×. Distil models are **English-only**.
  - Source: https://amical.ai/blog/whisper-large-v3-turbo-vs-large-v3 — read 2026-12-13, `index`.

**Verdict:** turbo's accuracy cost on conversational/meeting English is ~0.2 WER points — inside run-to-run noise for noisy recordings — for a >2× ASR speedup. distil-large-v3's extra speed is real but its long-form penalty (~1.4 points vs turbo) is exactly wrong for 30-min–3.5-h conversational files. **Test turbo first; skip distil.**

**Parakeet-TDT / Canary (NeMo):** Headline speed is genuine — NVIDIA claims RTFx 1,212 (Parakeet-TDT 1.1B) in optimized (non-HuggingFace) conditions; a secondary analysis cites Parakeet-TDT-0.6B-v3 at RTFx 3,333 on A100 vs Whisper large-v3 at 145.5, with comparable FLEURS WER (Parakeet 6.79% vs Whisper 6.51% on Ukrainian FLEURS — clean read speech, not noisy conversation).

- Sources: https://developer.nvidia.com/blog/nvidia-speech-and-translation-ai-models-set-records-for-speed-and-accuracy/ and https://ete.ua/en/server-dlia-redaktsii-rozshyfrovka-subtytry-arkhiv/ — read 2026-12-13, `index`.
- **But diarization annihilates the advantage:** the same analysis cites NVIDIA L40S figures of RTFx 3,638 for Parakeet CTC *without* diarization vs **101.5 with it**; and an independent RTX 3060 measurement of a 60-min file: Parakeet ASR 20 s, **pyannote diarization ~97 s of the 152 s total**. Parakeet/Canary have no built-in diarization in the open NeMo path — pyannote is still paid — and no published benchmark on a T4, on noisy multi-speaker conversational English, or inside Colab was found (see Could not verify). Canary-1B-v2 is slower than Parakeet (RTFx ~749 on A100 in the same table) with no accuracy advantage for English.
  - Sources: https://ete.ua/en/server-dlia-redaktsii-rozshyfrovka-subtytry-arkhiv/ and https://prepis.ms-ic.cz/manual/en/admin/hardware/ — read 2026-12-13, `index`.
- **Verdict:** Parakeet is a credible *experiment* (especially via a hosted endpoint, §4), not a drop-in Colab replacement: NeMo's install weight works against the cold-start problem, and once diarization is included the end-to-end gain over turbo shrinks to a small multiple at best.

### 2. Diarization bottleneck

**The only published stage breakdown for a long file (OpenTranscribe, 3.3-h podcast, RTX A6000, page-fetched):**

| Configuration | Total | ASR | Alignment | Diarization | Speaker assign |
|---|---|---|---|---|---|
| WhisperX + wav2vec2 alignment | 706 s | 75 s | **389 s (55%)** | 194 s (27%) | 10.2 s |
| WhisperX, alignment OFF | 304 s | 76 s | — | 198 s | 0.04 s |
| Native faster-whisper (DTW word times) + pyannote v4 | 332 s | 105 s | — | 192 s | 0.5 s |

Speaker-assignment accuracy with DTW timestamps: **95.2% vs ~96% with wav2vec2 alignment** — negligible for multi-second diarization turns. After alignment is removed, **diarization becomes ~58–64% of remaining time**, and its dominant sub-stage is embedding extraction (~40–50 s per audio-hour on an A6000; segmentation ~10–15 s, clustering ~5–10 s, CPU).

- Source: https://docs.opentranscribe.app/docs/features/pipeline-optimization/ — read 2026-12-13, `page fetch`.

Caveats: A6000 ≠ T4 (absolute times will be several× slower on T4; proportions are the transferable part), and WhisperX's current README advertises **Numba-accelerated alignment, "up to 30×–100×" faster** — if a 3.8.6 install can enable that, alignment's share may already be lower. Test both: alignment off (DTW timestamps) vs Numba-accelerated alignment, on the same file.

- Source: https://github.com/m-bain/whisperX — read 2026-12-13, `index`.

**Faster alternatives / tunings:**

- **pyannote community-1 (pyannote.audio 4.x) instead of 3.1** — model-card DER improves on every set (AMI headset 18.8%→17.0%, AliMeeting 24.5%→20.3%, DIHARD-3 21.4%→20.2%, VoxConverse 11.2%→11.2%), and community-1 adds an "exclusive" single-speaker-per-instant mode designed for Whisper-style word assignment.
  - Sources: https://localaimaster.com/blog/transcribe-with-speaker-names and https://vexascribe.com/pyannote-audio — read 2026-12-13, `index`.
- **Tell it the speaker count** (`min_speakers`/`max_speakers`, or exact `num_speakers`): widely recommended as the single most valuable diarization argument — **but** a small Dec 2026 pilot (6 recordings, run by a transcription vendor, preliminary, intervals overlap) found giving community-1 the true count did *not* help on average (DER 0.167 automatic vs 0.170 given). Sources disagree; with a narrow 2–4 range, bounding `min=2, max=4` is still low-risk, but don't expect a DER miracle.
  - Sources: https://sameralqaisi.me/speech-to-text/techniques/speaker-diarization-who-said-what/ and https://longscribe.com/research/speaker-diarization-benchmark/ — read 2026-12-13, `index`.
- **pyannote batch sizes:** `embedding_batch_size` defaults to 1 in pyannote (one kernel launch per chunk-speaker pair; ~850k launches for a 4.7-h/8-speaker file). Raising it to 32 cut launches 32× but OpenTranscribe measured **no speed change (within ±5%)** — only predictable VRAM. A documented-but-unshipped DataLoader/pinned-memory prefetch is *estimated* at +10–30% on embedding extraction. Don't chase this expecting a speedup.
  - Source: https://docs.opentranscribe.app/docs/features/pipeline-optimization/ — read 2026-12-13, `page fetch`.
- **NVIDIA Sortformer (NeMo):** very fast on paper (~214× RT in one comparison report) and strong on short ≤4-speaker clips, **but** capped at 4 speakers, ~90-s windows (long files must be chunked and stitched, which degrades it), CC-BY-NC (non-commercial) weights, and in one 2026 study it was far worse than pyannote on long AMI meetings (DER 0.242 vs 0.122). For 30-min–3.5-h files this is a poor trade despite the speed headline.
  - Sources: https://deepforgehub.com/speaker-diarization-models-report-2026/ and https://deraison.ai/ai-helpers/docs/vocal-helper-doc/vocal_helper.diar.html — read 2026-12-13, `index`.
- **3D-Speaker:** its published advantage is on Chinese sets (AISHELL-4 DER 10.30% vs pyannote 3.1's 12.2%). No English advantage was found; skip for conversational English.
  - Source: https://deepforgehub.com/speaker-diarization-models-report-2026/ — read 2026-12-13, `index`.
- **Structural wins that do work:** (a) drop/accelerate alignment (above); (b) 45-minute chunking plus ECAPA cross-file matching already solves the hardest part of chunk-parallel diarization (label permutation across chunks) — diarizing chunks independently and re-uniting identities via voiceprints is sound; (c) run diarization only on VAD speech regions and skip it entirely for single-speaker files.

### 3. Killing the cold start

**Drive caching — works, with an I/O caveat.** The standard recipe is real: mount cloud storage, set `HF_HOME` / `HF_HUB_CACHE` (and the faster-whisper/CTranslate2 model dir) to a path on it **before importing any HF library**, and models are not re-downloaded. The documented trade-off: **network-filesystem I/O is significantly slower than local disk**, so loading a multi-GB model *through* the mount every run can eat much of the saving.

- Sources: https://openillumi.com/en/en-colab-hf-cache-persist-gdrive/ and https://discuss.huggingface.co/t/what-s-the-easiest-way-to-load-a-pre-trained-hugging-face-model-in-python-or-in-a-notebook/172066 — read 2026-12-13, `index`.
- **Better hybrid (engineering recommendation, not a sourced benchmark):** store *one tarball* on the mounted storage — the CT2-converted model plus a wheelhouse of pinned wheels — and extract it to local disk at startup. One sequential read is fast; thousands of small filesystem accesses are not. Also prefer `uv pip install` from the wheelhouse and `--no-deps` where safe: much of the 9–10 min is dependency resolution plus downloads, not irreducible work. Expect this to cut setup to ~2–4 min (ESTIMATE), not zero — which is why §5's architectures matter more.

**Colab Pro / Pro+ (US prices, read from Colab's pricing page by multiple sources in Nov–Dec 2026):**

| Plan | Price | Compute units | Notes |
|---|---|---|---|
| Pay As You Go | $9.99 / 100 CU | one-off, 90-day expiry | — |
| Pro | $9.99/mo | 100/mo | T4/L4/A100-40 access when available |
| Pro+ | $49.99/mo | 600/mo | Priority premium GPUs (incl. H100/G4), **background execution up to 24 h with browser closed** |

Measured burn rates (Google publishes no table; user-measured, Jul–Oct 2026, and reported to have risen ~20–30% in late Oct 2026 — treat as approximate): 100 CU ≈ **80–93 h T4, ~60–65 h L4, ~18–19 h A100-40**. At this volume, even unoptimized, roughly 3–7 GPU-hours/week are needed — Pro's 100 CU is ample on L4 or A100. L4 is the value pick (~1.5–1.9 CU/h, 24 GB, much faster than T4 for Whisper); A100 makes the whole 3-h pipeline a few minutes of GPU time but burns units ~3.5× faster than L4. Pro (not Pro+) does **not** keep running with the browser closed — but with the official CLI (below) it doesn't need to.

- Sources: https://fastero.com/blog/google-colab-pro , https://fastero.com/blog/colab-compute-units , https://gpuperhour.com/blog/google-colab-alternatives — read 2026-12-13, `index`.

**Kaggle (free):** ~**30 GPU-hours/week**, **T4×2** (the P100 was retired 2026-09-15), sessions up to 12 h, and — critically — **headless execution is a first-class feature**: "Save & Run All (Commit)" runs in the background with the browser closed, and the Kaggle API/CLI (`kaggle kernels push`) can push and run a notebook "without ever opening an interactive session", per Kaggle's own GPU-tips page. Frictions: no native Drive mount (audio/models must arrive as Kaggle Datasets or be downloaded in-notebook with separate credentials/links), 20 GB working directory, and scheduled notebooks are reportedly **CPU-only** (from a Kaggle discussion thread; date/currency unverified — see Could not verify), so a GPU notebook still needs an external trigger to `kernels push` it.

- Sources: https://www.kaggle.com/page/GPU-tips-and-tricks , https://fastero.com/blog/kaggle-gpu , https://www.kaggle.com/discussions/getting-started/293861 — read 2026-12-13, `index`.

**Other persistent/cheap GPU:** RunPod Pods from ~$0.27–0.44/h for small GPUs and serverless 24 GB class at $0.69–0.75/h (§4) are the usual "just rent a box" fallback; Vast.ai was cited at $0.67/h for A100 (spotty availability). None beats scale-to-zero at a spiky 5–15 files/week pattern.

- Sources: https://www.runpod.io/product/serverless and https://gpuperhour.com/blog/google-colab-alternatives — read 2026-12-13, `index`.

### 4. Hosted / serverless alternatives

All prices are published list / pay-as-you-go, read Nov–Dec 2026 from vendor pages (via the dated secondary readings cited). **Per-week = price × 10–20 audio-hours.** "Speaker ID" = matching to *enrolled* voiceprints (the ECAPA step), as distinct from anonymous diarization.

| Option | Price / audio-hour (diarization) | $/week at 10–20 h | Speaker ID (enrolled) | Timestamps | Privacy (default) | API trigger, no UI? |
|---|---|---|---|---|---|---|
| **Serverless GPU, own pipeline (L4)** | $0.74/GPU-h (Dec 12 reading; $0.80 in Nov reading) — ≈$0.05–0.10/audio-h at pipeline RTF (ESTIMATE) | **~$0–1.25, covered by $30/mo starter credit** | **Yes — own ECAPA code runs there** | Word-level (own pipeline) | Own container/infra; no transcription-vendor training programme | Yes: cron, web endpoints, Python SDK |
| **RunPod Serverless (own pipeline)** | 24 GB class $0.69–0.75/GPU-h | ~$0.60–1.50 (ESTIMATE, same math) | Yes — own code | Word-level (own pipeline) | Own container | Yes: REST endpoint, scale-to-zero |
| **Replicate (community WhisperX)** | Per-run, input-dependent: example runs $0.011 (A100-80GB) – $0.064 (L40S large-file variant); A100 ≈$0.00168/GPU-s via a mirror | ~$1–4 (ESTIMATE — no per-hour rate exists) | No (anonymous diarization only; ECAPA post-processing must run elsewhere) | Word-level (WhisperX alignment) | Community model on Replicate infra; retention terms not verified | Yes: API + webhooks |
| **fal.ai (Whisper)** | Compute-second billing ($0.003/compute-s per a schema mirror); secondary analysis: Whisper large-v3 ≈$1.15/1,000 min ≈ $0.069/audio-h, diarization extra pro-rata | ~$0.70–1.40 + diarization (ESTIMATE) | No | Segment or **word** (`chunk_level`) | Not verified | Yes: queue API + webhooks (official docs, page-fetched) |
| **Deepgram Nova-3 (pre-recorded)** | **$0.0043/min = $0.258/h, diarization included** (streaming promo $0.0048/min; diarization +$0.0020/min on streaming) | **$2.58–5.16** | No enrolled voiceprint ID found | Word-level | **Audio+transcripts join Model Improvement Program by default; send `mip_opt_out=true` on every request for zero retention** | Yes: API + callbacks |
| **AssemblyAI STT-3.7 / Universal-2** | $0.21/h / $0.15/h **+ $0.02/h diarization** = $0.23 / $0.17 | **$1.70–4.60** | **No — vendor states it does diarization, not persistent recognition; embeddings are computed in memory and not stored as voiceprints** | Word-level | Subset of files may be used for training per contract unless opted out / BAA / EU endpoint (paid plans) | Yes: API + webhooks/polling |
| **Gladia Solaria-3 / Solaria-1 (async)** | **€0.16/h / €0.27/h, diarization included** | **€1.60–5.40** | No enrolled ID found | Word-level | Not verified in this research | Yes: API + callbacks |
| **Speechmatics** | **Conflicting readings:** Melia 1 $0.12/h vs $0.24/h; Standard $0.45/h; Enhanced $0.38–0.75/h; diarization included | $1.20–7.50 depending on model/source | Diarization + speaker *identification* features are marketed, but enrolled-voiceprint workflow was not verified from a primary page | Word-level | Opt-in training (per policy comparison); on-prem/container deployment exists (unique here) | Yes: API |
| **Rev AI Reverb** | **$0.20/h English, diarization included** ($0.30/h other languages) | **$2.00–4.00** | No enrolled ID found | Word-level | Not verified | Yes: API |
| **OpenAI whisper-1 / gpt-4o-transcribe(-diarize) / gpt-transcribe** | $0.36/h / ~$0.36/h / $0.27/h (gpt-transcribe, no diarization documented) | $2.70–7.20 | Diarize model accepts up to 4 known-speaker reference clips (2–10 s) — the only hosted near-equivalent, **but it is being shut down** | Segment/word (model-dependent) | API data not used for training by default (per policy comparison) | Yes: API — **but 25 MB/file limit** and see below |

**OpenAI is effectively disqualified for this use case:** the transcription endpoint caps files at **25 MB** (≈13 min at 256 kbps, ≈50 min as 64 kbps mono — 3.5-h WAVs would need aggressive compression + chunk-stitching), and on 2026-08-26 OpenAI deprecated **whisper-1, gpt-4o-transcribe, gpt-4o-mini-transcribe and gpt-4o-transcribe-diarize, all shutting down 2027-02-26**, with `gpt-transcribe` ($0.0045/min) as the named replacement and **no documented diarization successor** as of Nov 2026.

- Sources for this table: Deepgram https://deepgram.com/pricing ; AssemblyAI https://www.assemblyai.com/blog/speech-to-text-api-pricing and https://www.assemblyai.com/blog/speaker-diarization-vs-recognition ; Gladia/Speechmatics/Rev via https://statwharf.com/best/speech-to-text-apis/ and https://resources.rework.com/tools/ai-data-infra/best-speech-to-text-apis-2026 ; OpenAI via https://getaight.ai/blog/openai-transcription-api-pricing/ and https://pipefetch.com/tools/transcription-cost-calculator ; serverless GPU pricing via https://freakyjolly.com/modal-gpu-tutorial/ and https://www.revoyant.com/product/modal ; RunPod https://www.runpod.io/product/serverless ; Replicate https://replicate.com/victor-upmeet/whisperx-a100-80gb?input=python and https://internal.replicate.com/victor-upmeet/whisperx-a40-large ; fal https://fal.ai/models/fal-ai/whisper/api?platform=http (`page fetch`) and https://telli.sh/blog/open-weight-speech-recognition ; privacy https://www.aipolicydesk.com/blog/speech-to-text-api-data-retention-zdr-comparison-2026 — all read 2026-12-13, `index` unless noted.

**Timing note:** no vendor publishes a wall-clock for a 3-h file, and no independent 3-h benchmark was found (see Could not verify). Hosted batch APIs are generally much faster than real-time, but for a ~350 MB WAV, **upload time and queueing can dominate** — transcoding to FLAC/Opus for upload (lossless/near-lossless, ~40–60% smaller) is a free win for any API route.

### 5. Automation

**The pattern that works everywhere:** a tiny, cheap *watcher* (polling, not processing) + an API-first *worker*.

1. **Apps Script watcher (free, no server):** a time-driven trigger (every 5 min is the documented sensible default) lists the storage folder, compares `dateCreated` against a stored cursor, and POSTs new-file IDs to a worker webhook. Keep the script to trigger-only: Apps Script executions cap at **6 minutes**, so it must never transcribe.
   - Source: https://www.appscript.dev/automations/drive/build-a-watched-folder-processing-pipeline/ — read 2026-12-13, `index`.
2. **Worker options, all API-first with no browser UI:** serverless GPU (scheduled poller for a self-contained storage poller — no Apps Script needed at all — plus web endpoints), Replicate/fal (queue + webhook callbacks), Deepgram/AssemblyAI/Gladia/Rev (submit URL/file → callback), RunPod Serverless (REST job submit + webhook), Kaggle (`kaggle kernels push` from any cron host), Colab (official CLI, below).
3. **Storage access from a worker:** use the storage API with a service account (folder shared to it) or an OAuth refresh token stored as a provider secret. The storage service itself has no native "new file" webhook suitable for arbitrary folders without a watch channel + public endpoint — in practice everyone polls; at 5–15 files/week, 15–30-min polling latency is irrelevant.

**Colab terms — the important nuance:** Colab's official FAQ says free runtimes *without a positive compute-unit balance* disallow "remote control such as SSH shells, remote desktops" and "**bypassing the notebook UI** to interact primarily via a web UI", and such runtimes "may be terminated at any time without warning"; buying a paid plan and maintaining a positive balance removes those free-tier restrictions. All managed runtimes, paid or free, still prohibit web-service hosting/media serving unrelated to interactive compute, proxies, multi-account limit evasion, etc. **Unofficial headless-Colab hacks (browser automation of the notebook UI, keep-alive scripts, tunnelled SSH on the free tier) sit squarely in the restricted category** — risk is runtime termination and account restriction, for zero benefit now that an official path exists:

- **Google's official `google-colab-cli`** (repo created 2026-04-17, Apache-2.0): `colab new --gpu L4`, `colab run script.py` (provision → execute → retrieve outputs → teardown in one command), `colab drivemount`, `colab install` (via `uv`), `colab exec -f notebook.ipynb`. Its README explicitly advertises "headless automation, and AI agent integrations". This converts Colab Pro into a legitimately scriptable batch GPU.
  - Sources: https://research.google.com/colaboratory/faq.html?hl=en and https://github.com/googlecolab/google-colab-cli (`page fetch`) — read 2026-12-13.

### 6. Accuracy on noisy real-world audio

- **VAD: worth it, and it's the highest-value accuracy knob after the model itself.** In a Nov 2026 multi-corpus study (DeepFilterNet3 + Silero VAD + faster-whisper large-v3, five English corpora incl. CHiME-6), **external-VAD routing lowered WER in all 10 matched utterance-based comparisons (by 0.1–5.3 points)**. WhisperX already VAD-segments (pyannote VAD by default, Silero available); in plain faster-whisper, `vad_filter=True` with Silero, `language="en"` pinned, and `condition_on_previous_text=False` are the standard hallucination-suppression trio. Tune Silero threshold/padding on target audio: too aggressive clips quiet speech (deletions), too lax admits TV/music (insertions/hallucinations).
  - Sources: https://www.mdpi.com/2076-3417/16/22/11262/pdf and https://sameralqaisi.me/speech-to-text/engines-and-tools/running-whisper-locally/ — read 2026-12-13, `index`.
- **Denoising / DeepFilterNet as a blanket pre-process: not supported for this use case.** The same multi-corpus study found denoising "helped substantially only on the CHiME-6 close-talk channel", and cites a contemporaneous evaluation where **speech-enhancement preprocessing degraded ASR in all 40 tested model/noise combinations** (medical speech). An independent Dec 2026 measurement series likewise found **no enhancement engine beat raw audio on pooled WER** (gains appeared only in a subset of low-SNR conditions, paid for with invented-word insertions elsewhere). Whisper was trained on noisy real-world audio; enhancement artifacts are out-of-distribution for it. **Conditional use only:** if a specific recording is nearly unintelligible, try a DeepFilterNet pass on a copy and A/B a 5-min sample — never as a default stage, and never before diarization/voiceprint extraction (it suppresses exactly the background voices those stages need).
  - Sources: https://www.mdpi.com/2076-3417/16/22/11262/pdf and https://www.anecho.ai/blog/does-noise-suppression-help-stt — read 2026-12-13, `index`.
- **`initial_prompt` / glossary: real but small and hard-capped.** OpenAI's official prompting guide: only the **last 224 tokens** of the prompt are used, silently. Use it for a compact list of recurring proper nouns (speaker names, places, domain terms) *as natural sentence-like text* (Whisper follows style, not instructions). It biases close calls; it does not fix masked/unintelligible audio, and an over-long glossary silently loses its head. A post-hoc find/replace dictionary for names is more reliable for terms that matter.
  - Source: https://developers.openai.com/cookbook/examples/whisper_prompting_guide — read 2026-12-13, `index`.
- **Word/segment confidence flagging: worth it, nearly free.** faster-whisper exposes per-word `probability` (with DTW word timestamps), per-segment `avg_logprob`, `no_speech_prob` and `compression_ratio`. Flag words with probability < ~0.5 and segments with avg_logprob < −1.0 / no_speech_prob > 0.6 for spot-checking instead of re-listening to whole files. Caveat from the literature: confidence does **not** reliably detect hallucinations (a hallucinated sentence can be high-confidence) — treat flags as a review queue, not a correctness guarantee.
  - Sources: https://deepwiki.com/SYSTRAN/faster-whisper/4.4-output-formats and https://memozero.io/en/glossary/confidence-speech-recognition/ — read 2026-12-13, `index`.
- **Overlapping speech: still largely unsolved — flag-don't-separate is correct.** When two people talk at once, a diarization embedding is a mixture and gets assigned to one speaker or a spurious cluster; Whisper itself interleaves the louder voice's words. Research systems (DiCoW / SE-DiCoW, diarization-conditioned Whisper) improve speaker-attributed WER on benchmarks but are not production drop-ins for WhisperX. No credible 2026 source claims solved overlap separation for in-the-wild mono recordings. Keep flagging overlap regions (pyannote community-1 detects them natively) and, if overlap matters in a specific file, that is the file to send to a human or to accept as degraded.
  - Sources: https://sameralqaisi.me/speech-to-text/techniques/speaker-diarization-who-said-what/ and https://www.emergentmind.com/topics/diarization-conditioned-whisper-dicow — read 2026-12-13, `index`.
- **Music/TV background:** a music-identification pass on non-speech regions is a sensible complement; VAD threshold tuning (above) is what stops TV dialogue becoming phantom transcript — expect some TV-speech leakage regardless, since to the model it *is* speech.

### 7. Voice identification (ECAPA-TDNN)

**Yes — ECAPA-TDNN + cosine is still the mainstream, well-supported approach in 2026** (≈0.87% EER on VoxCeleb1-O for SpeechBrain's ECAPA; 192-d embeddings, trained on VoxCeleb). A June 2026 open-source survey concludes the same: "ECAPA-TDNN is the current mainstream, well-supported choice". The architecture (diarize → embed each anonymous speaker → match to enrolled centroids) is the standard chain.

- Sources: https://papertocode.dev/phases/6/06-06-speaker-recognition-verification and https://github.com/kenhayward/diariz/blob/HEAD/docs/Speaker_Identification_and_Verification.md — read 2026-12-13, `index`.

**Improvements / pitfalls, in order of expected value:**

1. **Embed long, clean material only.** Accuracy "climbs steeply up to ~10–20 s of speech; sub-2 s utterances are unreliable" and EER "degrades sharply below 3 seconds". Embed the *concatenation of a speaker's longest turns* (or average embeddings over several ≥5–10 s windows), never single short interjections. This is the most likely source of false accepts/rejects at an inherited threshold like 0.55.
2. **Enrollment quality beats threshold tuning.** Use **≥3–5 clean samples per person, averaged into a centroid** (or median-of-scores, which tolerates one bad enrollment); one noisy enrollment "poisons the anchor". Re-enroll from verified clean segments of past transcripts — a running pipeline generates ideal enrollment material continuously.
3. **Thresholds must be calibrated on target data, not inherited.** Published "typical" ECAPA thresholds range from ~0.25 (SpeechBrain's own similarity examples) to 0.75 in generic verification code — the spread itself proves thresholds are domain/channel-dependent. Build a small held-out set of known same/different speaker pairs from the target recordings, plot the score distributions, and pick the threshold at the preferred false-accept rate (for speaker identification, false accepts are worse than anonymous leftovers — err high). Also require a **margin** over the second-best enrolled speaker, not just an absolute threshold.
4. **Channel mismatch is the known weakness:** VoxCeleb-trained ECAPA ≠ far-field conversational audio. Mitigations: enroll from the *same kinds* of recordings being matched against (see 2), L2-normalize embeddings before cosine, and consider score normalization (AS-norm) or a PLDA back-end if simple cosine plateaus.
5. **Newer embeddings exist but are not a clear upgrade:** WavLM-large SV (~0.42% EER, 316M params, ~20× slower than ECAPA in one table) and ReDimNet (~0.39% EER, 2024) beat ECAPA on VoxCeleb leaderboards; pyannote's own embedding (~0.65% EER in the same table) would allow reuse of diarization embeddings. None has ECAPA's tooling maturity in SpeechBrain, and VoxCeleb EER gaps of ~0.4 points may not survive a noisy channel. Worth a one-off A/B on held-out pairs only if ECAPA calibration (1–3) disappoints.
   - Source: https://code-verse-academy.vercel.app/tutorials/ai-from-scratch-vol2-deep-learning/ch47-speaker-recognition-verification — read 2026-12-13, `index` (single secondary source for the comparative EER table — treat exact figures cautiously).

---

## (a) Ranked improvements to the existing Colab setup

| # | Change | Expected gain (basis) | Effort / risk |
|---|---|---|---|
| 1 | **Drop wav2vec2 alignment** (use faster-whisper batched inference + DTW word timestamps), *or* enable WhisperX's Numba-accelerated alignment and measure | Alignment was 55% of pipeline time in the A6000 breakdown; dropping it cut total 706→304 s (**~2.3×**). ESTIMATE for a 3h12m file: pipeline ~30 min → ~14–18 min. Speaker-assignment cost ~0.8 pp | Low. Word timestamps get slightly less precise; keep alignment only if subtitle-grade timing is needed |
| 2 | **Switch large-v3 → large-v3-turbo** | ASR ~2.3–2.7× faster; WER +~0.2 pp on AMI/long-form. Compounds with #1 | One-line change; A/B 2–3 hard files first |
| 3 | **Raise batch_size; use float16 (or int8_float16 to fit a bigger batch)** | Batch 1→8 was 63→17 s in faster-whisper's benchmark; int8 alone ≈ no speed, it buys VRAM headroom for batching | Tune on T4 (16 GB): try batch 16/32; watch OOM on long VAD segments |
| 4 | **Cached model + wheelhouse tarball, extracted to local disk; `uv` install** | Setup 9–10 min → ESTIMATE 2–4 min | Medium one-time packaging; direct-loading through a network filesystem is the trap to avoid |
| 5 | **Upgrade diarization to pyannote community-1** (if still on 3.1) + bound speakers `min=2, max=4` | DER −1 to −4 points on published sets; better speaker counting | Low; gated model, accept terms once |
| 6 | **Batch all pending files in one runtime session** (resume cache already enables this) + process in parallel across 45-min chunks where VRAM allows | Amortizes setup + model load over 5–15 files instead of per-file; model-load alone is ~15 s/file even warm | Low; mostly orchestration |
| 7 | **Trigger headlessly with the official Colab CLI** (`colab run --gpu L4 …`) from a local cron / watcher poller — **requires a paid compute balance (Pro $9.99) to stay within the FAQ's free-tier restrictions** | Eliminates babysitting entirely; L4 also ~2–4× T4 throughput per GPU-hour (ESTIMATE from hardware class) | Low–medium; new in 2026, expect rough edges |
| 8 | **ECAPA fixes: long-window embeddings, multi-sample centroids, calibrated threshold + margin** (§7) | Fewer false accepts / fewer anonymous speakers; no time cost | Low; needs a small labelled pair set |
| 9 | **Confidence flagging** (word probability, avg_logprob, no_speech_prob) in post-processing | Cheaper review; no WER change | Low |
| 10 | **Do NOT add:** blanket denoising, distil-large-v3, Sortformer, insanely-fast-whisper swap | Each is neutral-to-negative for this use case per §1/§2/§6 | — |

**Combined ESTIMATE after #1–#4:** a 3h12m file in **~10–16 min wall-clock including setup** (vs 40+ min baseline), and a 92-min file in ~5–8 min — with the caveat that T4 stage proportions may differ from the A6000 breakdown.

## (b) Comparison: replacement architectures

Per-week cost at 10–20 audio-hours/week; 3-h file wall-clock is an ESTIMATE modelled from cited benchmarks + the baseline (no vendor publishes a 3-h figure).

| Architecture | $/week (10–20 h audio) | 3-h file wall-clock (EST.) | Automation | Speaker ID | Privacy | Maintenance |
|---|---|---|---|---|---|---|
| **Serverless GPU (own pipeline, L4, optimized per §a1–3)** | **~$0–1.25** (inside $30/mo starter credit; ~$3–5/mo if credit exceeded) | **~12–20 min** incl. ~1 min cold start (image prebuilt, weights in volume) | Native cron poller + web endpoints; scale-to-zero | **Yes (own ECAPA)** | Audio in own storage + own container only | Medium one-time port of the notebook to an app; then low |
| **Hosted API — AssemblyAI STT-3.7 (+diar.)** | $2.30–4.60 | Minutes + upload (unverified; upload of ~350 MB WAV may dominate — send FLAC) | API + webhook; watcher | **No** (diarization only, by vendor's own statement) | Opt-out/BAA/EU needed to keep files out of training pool | Lowest — no GPU code at all; ECAPA/music-ID still need a (CPU) home |
| **Hosted API — Deepgram Nova-3 pre-recorded** | $2.58–5.16 | Same caveat as above | API + callbacks | No | **Must set `mip_opt_out=true` every request** or audio is retained for model improvement | Lowest, as above |
| **Hosted API — Gladia / Rev AI** | €1.60–3.20 (Solaria-3) / $2.00–4.00 (Rev) | Same caveat | API + callbacks | No | Not verified | Lowest, as above |
| **Colab Pro + official CLI + cache (optimized pipeline)** | **$9.99/mo flat (~$2.50/week)**; 100 CU ≈ 60+ L4-hours, far above need | **~10–18 min** (L4; setup ~2–4 min with tarball cache) | CLI triggered by external poller; no background execution on Pro, but CLI runs don't need it | Yes (own ECAPA) | Audio stays in own Google account + Colab runtime | Low — smallest change from baseline |
| **Colab Pro+** | $49.99/mo (~$12.50/week) | ~6–12 min (A100 access + background execution) | Background execution up to 24 h, browser closed | Yes | Same as Pro | Low, but 5× the price for speed not needed at this volume |
| **Kaggle free (kernels push)** | $0 | Similar to Colab Free T4 (~25–40 min optimized, EST.) | Headless via API push; GPU scheduling reportedly unavailable, needs external trigger | Yes (own code) | Audio must be moved into Kaggle Datasets / downloaded in-notebook | Medium — storage friction, 30 h/week quota is ample but the plumbing is awkward |
| **Replicate WhisperX (community model)** | ~$1–4 (EST., per-run pricing) | ~5–15 min on A100/L40S (EST.) | API + webhooks | No (post-process elsewhere) | Community model; terms not verified | Low for ASR+diarization, but ECAPA/music-ID need a second system |
| **RunPod Serverless (own pipeline)** | ~$0.60–1.50 (EST.) | Similar to serverless GPU above | REST endpoint, scale-to-zero | Yes (own code) | Own container | Higher (build the worker/handler, manage network volumes) |

## (c) Recommended architecture

**Move the worker to serverless GPU (Starter tier, L4 — A10 for headroom), keep everything else.**

- **Watcher:** one cron function (every 15–30 min) listing the storage folder via its API (service account, folder shared to it), queuing new files, and marking them done in a small state file/volume. No local machine, no browser. (A watcher inside the storage provider triggering a webhook is an equally good trigger.)
- **Worker:** a GPU function whose **image is built once** with WhisperX/faster-whisper + pyannote + SpeechBrain + music-ID tooling, model weights baked in or on a persistent volume — so a run starts in seconds-to-~1 min, not 10. Pipeline: faster-whisper **large-v3-turbo, float16, batched, DTW word timestamps (no wav2vec2 alignment)** → **pyannote community-1** diarization (speakers bounded 2–4) on the existing 45-min chunks (keep the resume cache — functions can still die) → **ECAPA matching (with §7 fixes)** and the music-ID pass on a CPU function → transcript written back to storage, source file moved to a `done/` folder.
- **Why this one:** it is the only option that simultaneously (i) deletes the cold start *and* the babysitting, (ii) keeps the exact models, voiceprints and audio under the operator's control — no model-improvement programme to opt out of, no 25 MB limits, no deprecated diarization model, (iii) preserves enrolled-speaker identification, which **no hosted API in §4 offers as a replacement**, and (iv) is the cheapest option at this volume in practice (~$0/mo inside a $30 starter credit; ~$3–5/mo beyond it). Colab Pro + CLI is the close second and the right choice for the smallest possible change this week; hosted APIs are the right choice only if speaker *names* and privacy control are worth less than eliminating GPU code — and even then, budget a small CPU home for ECAPA/music-ID and A/B-test two hosted APIs on the two or three noisiest files before committing, because no published benchmark measures them on audio like this workload.

---

## Could not verify

- **No T4-specific end-to-end benchmark** of WhisperX vs faster-whisper vs insanely-fast-whisper on long conversational files was found, except insanely-fast-whisper's own T4 numbers (150 min, single podcast-style file). All stage proportions come from one A6000 system (OpenTranscribe); T4 proportions are extrapolated.
- **No wall-clock for a 3-hour file** is published by Deepgram, AssemblyAI, Gladia, Rev, Speechmatics, fal or Replicate; all 3-h figures in table (b) are labelled estimates.
- **Speechmatics pricing conflicts across secondary sources** (Melia 1 $0.12/h vs $0.24/h; Enhanced $0.38/h vs $0.75/h) — confirm on the vendor pricing page before budgeting. Its enrolled-speaker identification workflow was not verified from a primary page.
- **Serverless GPU per-second rates moved between Nov and Dec 2026 readings** (T4 $0.000164→$0.000150/s; L4 $0.000222→$0.000206/s); the report uses the later (Dec 12) reading and notes the earlier one.
- **fal.ai's Whisper price** does not appear on its official API page (fetched in full); the $/audio-hour figure relies on secondary sources.
- **Replicate has no per-hour WhisperX rate** — only per-run examples that vary with input; the $/week figure is an estimate.
- **Kaggle scheduled notebooks being CPU-only** comes from a Kaggle discussion thread of unclear currency; Kaggle's official pages confirm headless *commit/API* execution but the scheduling restriction could not be confirmed on an official page.
- **Colab compute-unit burn rates** are user-measured (Google publishes no table) and were reported to have risen in late Oct 2026; Pro/Pro+ dollar prices are consistent across multiple Nov–Dec 2026 readings of the official pricing page.
- **Parakeet/Canary accuracy on noisy, multi-speaker, conversational English** (as opposed to FLEURS/read speech and leaderboard sets) and their performance on a T4: no credible benchmark found.
- **Gladia, Rev AI and Replicate data-retention/training terms** were not verified from primary pages in this research.
- Whether a given WhisperX 3.8.6 notebook already enables Numba-accelerated alignment, which batch_size/compute_type it uses, and whether it loads pyannote 3.1 or community-1 — all three materially change the size of wins #1, #3 and #5 and should be checked in the notebook first.

## Sources

All read 2026-12-13. `page fetch` = full page fetched; otherwise `index` (search-index reading).

1. OpenTranscribe, Pipeline Optimization — https://docs.opentranscribe.app/docs/features/pipeline-optimization/ — `page fetch`
2. google-colab-cli (official) — https://github.com/googlecolab/google-colab-cli — `page fetch`
3. fal.ai, Whisper API docs — https://fal.ai/models/fal-ai/whisper/api?platform=http — `page fetch`
4. faster-whisper (PyPI, README benchmark) — https://pypi.org/project/faster-whisper/1.1.0/ — `index`
5. insanely-fast-whisper (PyPI, T4 benchmark) — https://pypi.org/project/insanely-fast-whisper/0.0.2/ — `index`
6. faster-whisper issue #1030 (turbo/distil benchmarks) — https://github.com/SYSTRAN/faster-whisper/issues/1030 — `index`
7. Distil-Large-v3.5 model card — https://huggingface.co/ctranslate2-4you/whisper-distil-large-v3.5-ct2-float32 — `index`
8. WhisperX repo — https://github.com/m-bain/whisperX — `index`
9. NVIDIA, Parakeet/Canary records — https://developer.nvidia.com/blog/nvidia-speech-and-translation-ai-models-set-records-for-speed-and-accuracy/ — `index`
10. Parakeet/Canary/diarization RTFx analysis — https://ete.ua/en/server-dlia-redaktsii-rozshyfrovka-subtytry-arkhiv/ — `index`
11. InkScriptio hardware measurements (Parakeet/Canary + pyannote timings) — https://prepis.ms-ic.cz/manual/en/admin/hardware/ — `index`
12. pyannote community-1 vs 3.1 DER — https://localaimaster.com/blog/transcribe-with-speaker-names and https://vexascribe.com/pyannote-audio — `index`
13. LongScribe diarization pilot — https://longscribe.com/research/speaker-diarization-benchmark/ — `index`
14. Speaker diarization models report 2026 (Sortformer, 3D-Speaker) — https://deepforgehub.com/speaker-diarization-models-report-2026/ — `index`
15. Colab Pro pricing / compute units — https://fastero.com/blog/google-colab-pro , https://fastero.com/blog/colab-compute-units , https://gpuperhour.com/blog/google-colab-alternatives — `index`
16. Colab FAQ (restrictions) — https://research.google.com/colaboratory/faq.html?hl=en — `index`
17. Kaggle GPU tips (official) — https://www.kaggle.com/page/GPU-tips-and-tricks ; Kaggle limits — https://fastero.com/blog/kaggle-gpu — `index`
18. HF cache on Drive in Colab — https://openillumi.com/en/en-colab-hf-cache-persist-gdrive/ — `index`
19. Serverless GPU pricing (Dec 2026 readings) — https://freakyjolly.com/modal-gpu-tutorial/ , https://www.revoyant.com/product/modal — `index`
20. RunPod Serverless pricing — https://www.runpod.io/product/serverless — `index`
21. Replicate WhisperX — https://replicate.com/victor-upmeet/whisperx-a100-80gb?input=python , https://internal.replicate.com/victor-upmeet/whisperx-a40-large — `index`
22. Deepgram pricing (official) — https://deepgram.com/pricing — `index`
23. AssemblyAI pricing guide + diarization-vs-recognition — https://www.assemblyai.com/blog/speech-to-text-api-pricing , https://www.assemblyai.com/blog/speaker-diarization-vs-recognition — `index`
24. STT API pricing comparisons (Gladia, Speechmatics, Rev) — https://statwharf.com/best/speech-to-text-apis/ , https://resources.rework.com/tools/ai-data-infra/best-speech-to-text-apis-2026 — `index`
25. OpenAI transcription pricing/deprecation/25 MB — https://getaight.ai/blog/openai-transcription-api-pricing/ , https://pipefetch.com/tools/transcription-cost-calculator — `index`
26. STT data-retention comparison — https://www.aipolicydesk.com/blog/speech-to-text-api-data-retention-zdr-comparison-2026 — `index`
27. Apps Script watched-folder pipeline — https://www.appscript.dev/automations/drive/build-a-watched-folder-processing-pipeline/ — `index`
28. Denoising/VAD multi-corpus study (MDPI, Nov 2026) — https://www.mdpi.com/2076-3417/16/22/11262/pdf — `index`
29. Noise suppression measurement series — https://www.anecho.ai/blog/does-noise-suppression-help-stt — `index`
30. OpenAI Whisper prompting guide (224 tokens) — https://developers.openai.com/cookbook/examples/whisper_prompting_guide — `index`
31. faster-whisper output/confidence fields — https://deepwiki.com/SYSTRAN/faster-whisper/4.4-output-formats — `index`
32. ECAPA-TDNN verification practice — https://papertocode.dev/phases/6/06-06-speaker-recognition-verification , https://github.com/kenhayward/diariz/blob/HEAD/docs/Speaker_Identification_and_Verification.md — `index`
33. Diarization failure modes / overlap — https://sameralqaisi.me/speech-to-text/techniques/speaker-diarization-who-said-what/ — `index`

---

*Scrub note: this public version describes the test workload by method and measurement only. No audio, transcripts, speaker names, or recording content from the original pipeline are included.*
