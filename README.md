# Real-time NeMo ASR

This command-line app captures microphone audio and uses NeMo's cache-aware
streaming encoder. It writes ordinary recognized words immediately and buffers
number and currency phrases until they can be formatted, preserving previous
sessions in `transcript.txt`.

## Setup

Use Python 3.11 in a NeMo-supported environment. NVIDIA CUDA on Linux is
recommended for responsive inference; CPU inference may be too slow to keep up
with live audio. On macOS, microphone access and audio-device support are
available, but NeMo dependency installation and model performance can vary.

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install -r requirements.txt
```

The first run downloads the pretrained ASR model and punctuation-model weights.

Start listening with:

```bash
python nemo_realtime_asr.py
```

Choose another NeMo ASR model or microphone device as needed:

```bash
python nemo_realtime_asr.py --model nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
python nemo_realtime_asr.py --device 2 --chunk-seconds 0.16
python nemo_realtime_asr.py --transcript-file live-transcript.txt
python nemo_realtime_asr.py --log-level DEBUG
```

Logging defaults to `INFO`, which reports startup settings, microphone or queue
warnings, and committed transcript text. Transcript words append to one
timestamped transcription line, wrapping after 15 words. Any other log ends
that line; silence endpoints also close it so speech after a pause starts on a
new timestamped line. `DEBUG`
additionally reports audio-frame duration,
inference time, queue backlog, silence endpoints, and formatting events without
including decoded words. Logs go to stderr; the transcript is written live to
the transcript file and is no longer echoed as an unstructured stdout stream.

By default, the recognizer processes a 160 ms audio frame (two 80 ms model
streaming frames) and uses the model's 13-frame right-context setting to improve
recognition at the cost of roughly one second of additional lookahead. Ordinary
English words are written to the transcript and `ws.log` as soon as they are
decoded, without waiting for silence. An unfinished trailing subword is held
across audio updates so partial tokenizer pieces do not leak into the transcript
or logs. Number, currency, date, and time segments are held until the next
ordinary word arrives, then formatted and written; if no ordinary word follows,
they flush at phrase end or on
`Ctrl+C`. Spoken times with AM/PM, month/day dates, and identifiers mixing
letters and digits are normalized. Consecutive single-letter tokens are held
until the sequence ends.

## Reuse transcript buffering with another ASR

[`transcript_holding.py`](./transcript_holding.py) is self-contained and uses
only the Python standard library. Copy it beside another ASR script, create a
`LiveTranscriptWriter` with a seekable text file and a punctuation model that
implements `restore_punctuation(text)`, and send it each decoded text fragment:

```python
from transcript_holding import LiveTranscriptWriter

writer = LiveTranscriptWriter(transcript_file, punctuation_model)
for text, utterance_ended in asr_results:
    writer.append(text)
    if utterance_ended:
        writer.finalize_sentence()
writer.finish()
```

`append()` writes ordinary words immediately and holds structured number,
currency, date, time, and single-letter phrases until they can be resolved.
Call `finalize_sentence()` at the ASR's utterance boundary; `finish()` flushes
pending text during shutdown. The writer expects `transcript_file` to be
seekable because punctuation is applied by replacing the current sentence.

The local punctuation model restores punctuation for the full sentence after
about 0.64 seconds of silence, updating `transcript.txt` with the result.
Punctuation does not change recognized-word casing.
Live `ws.log` text is not delayed for punctuation. It does not print a
separate `Final:` line. Common dollar,
euro, pound, rupee, and yen amounts are supported, including grouped amounts
such as “eighteen seventy nine fifty” → `1,879.50`. Spoken million, billion,
and trillion scales remain words, for example `2 million 300,000`, instead of
being expanded to all digits. Digit-by-digit sequences and spoken times are
formatted when the phrase is complete.
Captured frames are kept in an unbounded FIFO queue, so
temporary inference slowdowns add transcript latency instead of causing the
app to discard queued frames. The app warns when ASR falls more than two seconds
behind. If it stays behind, latency and memory use will continue to grow; this
prevents app-side queue drops but cannot correct ASR recognition errors or
microphone/driver input overflows. Chunk durations must be an integer multiple
of the model's 80 ms streaming stride; 150 ms does not align, so 160 ms is used
as the nearest supported duration. The sentence-end silence threshold remains
about 0.64 seconds. CPU inference uses one PyTorch thread to avoid
oversubscription on macOS.
