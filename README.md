# transcription-pipeline-improvements

**The bottleneck wasn't the speech model. It was everything around it.**

A sourced bake-off and systems study of a long-form speech-to-text pipeline — WhisperX, faster-whisper, diarization, alignment, cold starts, and hosted alternatives — measured against one hard workload: long conversational recordings (30 minutes to 3.5 hours, 2–4 speakers, real-world noise) at 10–20 hours of audio per week.

Full write-up: **[REPORT.md](REPORT.md)**

## What was tested

Baseline pipeline under study:

- Google Colab free tier, T4 GPU
- WhisperX 3.8.6 with Whisper `large-v3`, pyannote speaker diarization, wav2vec2 word alignment
- 45-minute chunking with a per-chunk resume cache
- Speaker voice-matching against enrolled reference voiceprints (SpeechBrain ECAPA-TDNN embeddings, cosine threshold 0.55 in the baseline)
- Overlapping-speech regions flagged, not separated; music identified in non-speech regions

Measured baseline: ~9–10 minutes of cold setup on *every* run (disposable runtime), ~11× real-time transcription once warm, a 92-minute file in 26 minutes wall-clock, a 3h12m file in 40+ minutes — and no headless trigger. A person had to open a notebook UI and click Run.

Seven questions were researched with cited sources (December 2026): faster ASR on the same GPU, the diarization bottleneck, killing the cold start, hosted/serverless alternatives with pricing, automation without babysitting a UI, accuracy on noisy audio, and whether ECAPA-TDNN voice identification is still sound practice.

## What won

1. **Drop wav2vec2 alignment.** In the only published stage-by-stage breakdown found (3.3-hour file, RTX A6000), alignment took **55%** of total pipeline time, diarization 27%, ASR only 11%. Removing alignment and using faster-whisper's native DTW word timestamps cut total time from 706s to 304s — **2.3× faster** — with speaker-assignment accuracy of 95.2% vs ~96%.
2. **Switch `large-v3` → `large-v3-turbo`.** ~2.3–2.7× faster ASR in faster-whisper benchmarks at a word-error-rate cost of ~0.2 points on meeting-like audio (AMI: 16.13% vs 15.95%) and long-form audio (13.4% vs 13.2%). `distil-large-v3` is faster still but measurably worse on long-form — the wrong trade for multi-hour files.
3. **Batching is the lever, not quantization.** In faster-whisper's own benchmark, batch size 1→8 took a 13-minute file from 63s to 17s. `int8` alone bought ~6% speed — it buys memory headroom for a bigger batch, not speed.
4. **Architecture: serverless GPU running your own pipeline.** At 10–20 hours/week every credible option is cheap (hosted APIs $2–5/week, serverless GPU effectively $0–5/month inside starter credits, Colab Pro $9.99/month flat), so the decision turns on privacy, enrolled-speaker identification, and maintenance — not price. No hosted API in the study replaces enrolled-voiceprint identification.

Combined estimate after fixes 1–3 plus a cached-model startup: a 3h12m file in **~10–16 minutes wall-clock including setup**, vs 40+ minutes in the baseline.

## What changed in the pipeline

- Alignment removed from the default path (DTW word timestamps instead); alignment kept only where subtitle-grade timing is required
- Default model moved to `large-v3-turbo`, float16, largest batch that fits
- Diarization upgraded toward pyannote community-1, speaker count bounded to the known range
- Startup restructured around a prebuilt image / cached model tarball extracted to local disk — never loaded file-by-file through a network filesystem
- Voice matching hardened: long-window embeddings, multi-sample enrollment centroids, and a threshold calibrated on held-out pairs from the target channel instead of an inherited constant
- Blanket denoising, distil models, and a diarization-engine swap were tested on paper and **rejected** — see the report for why

## What this repo is

Documentation only — the research report and its sources. No audio, no transcripts, and no recording content of any kind is included. Test workloads are described by method and measurement, never by content.

## License

MIT — see [LICENSE](LICENSE).
