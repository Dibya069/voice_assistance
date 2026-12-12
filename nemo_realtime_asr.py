#!/usr/bin/env python3
"""Live microphone transcription using a pretrained NVIDIA NeMo ASR model."""

from __future__ import annotations

import argparse
import logging
import math
import queue
import time
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from transcript_holding import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    MAX_TRANSCRIPTION_LOG_WORDS,
    TRANSCRIPTION_LOGGER,
    LiveTranscriptWriter,
    TranscriptAppendingStreamHandler,
)


LOGGER = logging.getLogger("nemo_realtime_asr")
DEFAULT_MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
DEFAULT_CHUNK_SECONDS = 0.16
MIN_CHUNK_SECONDS = 0.08
SILENCE_ENDPOINT_SECONDS = 0.64
AUDIO_QUEUE_WARNING_SECONDS = 2.0
AUDIO_QUEUE_RECOVERY_SECONDS = 0.5
LOG_MEL_ZERO = -16.635
PUNCTUATION_MODEL = "oliverguhr/fullstop-punctuation-multilang-large"
def create_audio_queue() -> queue.Queue[tuple[np.ndarray, bool]]:
    return queue.Queue()


def load_punctuation_model() -> Any:
    from deepmultilingualpunctuation import PunctuationModel
    from transformers import pipeline

    class TransformersCompatiblePunctuationModel(PunctuationModel):
        def __init__(self) -> None:
            self.pipe = pipeline(
                "token-classification",
                model=PUNCTUATION_MODEL,
                aggregation_strategy="none",
                device=-1,
            )

    return TransformersCompatiblePunctuationModel()


class SilenceEndpointDetector:
    def __init__(self, threshold: float = 0.005, silence_chunks: int = 8) -> None:
        self.threshold = threshold
        self.silence_chunks_required = silence_chunks
        self.speech_active = False
        self.silence_chunks = 0

    def update(self, audio: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms >= self.threshold:
            self.speech_active = True
            self.silence_chunks = 0
            return False
        if not self.speech_active:
            return False

        self.silence_chunks += 1
        if self.silence_chunks < self.silence_chunks_required:
            return False

        self.speech_active = False
        self.silence_chunks = 0
        return True


class StreamingFeatureBuffer:
    def __init__(
        self,
        model: Any,
        sample_rate: int,
        chunk_seconds: float,
        buffer_seconds: float,
        device: Any,
    ) -> None:
        import torch
        import nemo.collections.asr as nemo_asr

        preprocessor_cfg = model.cfg.preprocessor
        self.device = device
        self.window_stride = float(preprocessor_cfg.window_stride)
        self.chunk_samples = round(chunk_seconds * sample_rate)
        self.chunk_feature_frames = round(chunk_seconds / self.window_stride)
        self.lookback_samples = round(self.window_stride * sample_rate)
        self.preprocessor = nemo_asr.models.ASRModel.from_config_dict(preprocessor_cfg).to(device)
        self.sample_buffer = torch.zeros(round(buffer_seconds * sample_rate), dtype=torch.float32)
        feature_buffer_frames = round(buffer_seconds / self.window_stride)
        if feature_buffer_frames < self.chunk_feature_frames:
            raise ValueError("The model streaming buffer is shorter than one audio frame.")
        self.feature_buffer = torch.full(
            (int(preprocessor_cfg.features), feature_buffer_frames),
            LOG_MEL_ZERO,
            dtype=torch.float32,
            device=device,
        )

    def update(self, audio: np.ndarray) -> tuple[Any, Any]:
        import torch

        audio_tensor = torch.from_numpy(audio.astype(np.float32, copy=False))
        if audio_tensor.numel() > self.sample_buffer.numel():
            raise ValueError("Audio frame is larger than the streaming feature buffer.")

        shift = audio_tensor.numel()
        if shift == 0:
            raise ValueError("Audio frame must not be empty.")
        self.sample_buffer[:-shift] = self.sample_buffer[shift:].clone()
        self.sample_buffer[-shift:] = audio_tensor
        samples = self.sample_buffer[-(self.lookback_samples + self.chunk_samples) :]
        samples = samples.to(self.device).unsqueeze(0)
        lengths = torch.tensor([samples.shape[-1]], device=self.device)
        features, _ = self.preprocessor(input_signal=samples, length=lengths)
        features = features.squeeze(0)

        extra_frames = features.shape[-1] - self.chunk_feature_frames - 1
        if extra_frames > 0:
            features = features[:, :-extra_frames]
        latest_features = features[:, -self.chunk_feature_frames :]
        if latest_features.shape[-1] != self.chunk_feature_frames:
            raise RuntimeError("NeMo did not produce the expected number of streaming feature frames.")

        self.feature_buffer[:, : -self.chunk_feature_frames] = self.feature_buffer[
            :, self.chunk_feature_frames :
        ].clone()
        self.feature_buffer[:, -self.chunk_feature_frames :] = latest_features
        feature_lengths = torch.tensor([self.feature_buffer.shape[-1]], device=self.device)
        return self.feature_buffer.unsqueeze(0), feature_lengths


def streaming_chunk_feature_frames(
    chunk_seconds: float, window_stride: float, subsampling_factor: int
) -> int:
    chunk_feature_frames = round(chunk_seconds / window_stride)
    if (
        not math.isclose(chunk_feature_frames * window_stride, chunk_seconds, abs_tol=1e-6)
        or chunk_feature_frames % subsampling_factor
    ):
        raise ValueError(
            "Chunk duration must be an integer multiple of the model's streaming frame "
            f"({window_stride * subsampling_factor:.2f} seconds for this model)."
        )
    return chunk_feature_frames


def silence_endpoint_chunk_count(chunk_seconds: float) -> int:
    return max(1, math.ceil(SILENCE_ENDPOINT_SECONDS / chunk_seconds))


class NemoStreamingRecognizer:
    def __init__(self, model_name: str, sample_rate: int, chunk_seconds: float) -> None:
        import torch
        import nemo.collections.asr as nemo_asr
        from omegaconf import open_dict

        torch.set_num_threads(1)
        self.device = torch.device("cpu")
        self.asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name, map_location=self.device
        )
        model_sample_rate = int(self.asr_model.cfg.sample_rate)
        if sample_rate != model_sample_rate:
            raise ValueError(
                f"The model expects {model_sample_rate} Hz audio, but --sample-rate is {sample_rate} Hz."
            )
        if not hasattr(self.asr_model, "joint"):
            raise ValueError("The selected model does not provide an RNNT decoder.")

        self.asr_model.change_decoding_strategy(decoder_type="rnnt")
        decoding_cfg = self.asr_model.cfg.decoding
        with open_dict(decoding_cfg):
            decoding_cfg.strategy = "greedy"
            decoding_cfg.compute_timestamps = False
            decoding_cfg.preserve_alignments = True
            decoding_cfg.greedy.max_symbols = 10
            decoding_cfg.fused_batch_size = -1
        self.asr_model.change_decoding_strategy(decoding_cfg)
        self.asr_model.eval()

        encoder = self.asr_model.encoder
        if not hasattr(encoder, "set_default_att_context_size"):
            raise ValueError("The selected model does not support cache-aware streaming.")
        encoder.set_default_att_context_size(att_context_size=[70, 13])

        model_chunk_size = encoder.streaming_cfg.chunk_size
        if isinstance(model_chunk_size, list):
            model_chunk_size = model_chunk_size[1]
        pre_encode_cache_size = encoder.streaming_cfg.pre_encode_cache_size
        if isinstance(pre_encode_cache_size, list):
            pre_encode_cache_size = pre_encode_cache_size[1]

        window_stride = float(self.asr_model.cfg.preprocessor.window_stride)
        subsampling_factor = int(self.asr_model.cfg.encoder.subsampling_factor)
        chunk_feature_frames = streaming_chunk_feature_frames(
            chunk_seconds, window_stride, subsampling_factor
        )
        encoder.setup_streaming_params(
            chunk_size=model_chunk_size // subsampling_factor,
            shift_size=chunk_feature_frames // subsampling_factor,
        )

        buffer_seconds = (pre_encode_cache_size + model_chunk_size) * window_stride
        self.feature_buffer = StreamingFeatureBuffer(
            model=self.asr_model,
            sample_rate=sample_rate,
            chunk_seconds=chunk_seconds,
            buffer_seconds=buffer_seconds,
            device=self.device,
        )
        self.cache_last_channel, self.cache_last_time, self.cache_last_channel_len = (
            encoder.get_initial_cache_state(batch_size=1)
        )
        self.previous_hypotheses = None
        self.blank_id = len(self.asr_model.tokenizer.vocab)

    def transcribe(self, audio: np.ndarray) -> str:
        import torch

        features, feature_lengths = self.feature_buffer.update(audio)
        with torch.inference_mode():
            (
                encoded,
                encoded_lengths,
                self.cache_last_channel,
                self.cache_last_time,
                self.cache_last_channel_len,
            ) = self.asr_model.encoder.cache_aware_stream_step(
                processed_signal=features,
                processed_signal_length=feature_lengths,
                cache_last_channel=self.cache_last_channel,
                cache_last_time=self.cache_last_time,
                cache_last_channel_len=self.cache_last_channel_len,
                keep_all_outputs=False,
                drop_extra_pre_encoded=self.asr_model.encoder.streaming_cfg.drop_extra_pre_encoded,
            )
            hypotheses = self.asr_model.decoding.rnnt_decoder_predictions_tensor(
                encoded,
                encoded_lengths,
                return_hypotheses=True,
                partial_hypotheses=self.previous_hypotheses,
            )
        self.previous_hypotheses = hypotheses
        return self._tokens_to_text(hypotheses[0].alignments)

    def _tokens_to_text(self, alignments: Any) -> str:
        token_ids = [
            int(alignment[1])
            for frame in alignments or []
            for alignment in frame
            if int(alignment[1]) != self.blank_id
        ]
        pieces = self.asr_model.tokenizer.ids_to_tokens(token_ids)
        return "".join(
            piece.replace("\u2581", " ") if piece.startswith("\u2581") else piece
            for piece in pieces
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="NeMo pretrained model name")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Microphone sample rate in Hz")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_CHUNK_SECONDS,
        help="Audio frame duration for each streaming update (default 0.16 seconds)",
    )
    parser.add_argument(
        "--transcript-file",
        default=str(Path(__file__).resolve().with_name("transcript.txt")),
        help="File to append the cumulative transcript to",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Input device index for sounddevice (default: system default)",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Logging verbosity (use DEBUG to trace chunk timing and queue state)",
    )
    args = parser.parse_args()
    if args.sample_rate <= 0 or args.chunk_seconds < MIN_CHUNK_SECONDS:
        parser.error("sample rate must be positive and chunk duration must be at least 0.08 seconds")
    return args


def configure_logging(level: str) -> None:
    handler = TranscriptAppendingStreamHandler()
    handler.setFormatter(
        logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    )
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[handler],
        force=True,
    )
    configured_level = getattr(logging, level.upper())
    for logger in (LOGGER, TRANSCRIPTION_LOGGER):
        logger.setLevel(configured_level)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    transcript_path = Path(args.transcript_file).expanduser().resolve()

    try:
        import sounddevice as sd
    except ModuleNotFoundError as exc:
        if exc.name != "sounddevice":
            raise
        raise SystemExit(
            "Missing sounddevice dependency. Install it with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    LOGGER.info(
        "Starting NeMo streaming ASR: model=%s sample_rate=%d chunk=%.0fms log_level=%s",
        args.model,
        args.sample_rate,
        args.chunk_seconds * 1000,
        args.log_level,
    )
    LOGGER.info("Loading NeMo model")
    recognizer = NemoStreamingRecognizer(args.model, args.sample_rate, args.chunk_seconds)
    try:
        punctuation_model = load_punctuation_model()
    except ModuleNotFoundError as exc:
        if exc.name not in {"deepmultilingualpunctuation", "transformers"}:
            raise
        raise SystemExit(
            "Missing punctuation dependency. Install it with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    LOGGER.info("Punctuation model is ready")
    chunk_frames = round(args.sample_rate * args.chunk_seconds)
    audio_queue = create_audio_queue()
    status_queue: queue.SimpleQueue[tuple[int, str]] = queue.SimpleQueue()
    audio_queue_lag_warning = Event()
    audio_queue_warning_frames = max(
        1, math.ceil(AUDIO_QUEUE_WARNING_SECONDS / args.chunk_seconds)
    )
    audio_queue_recovery_frames = math.ceil(
        AUDIO_QUEUE_RECOVERY_SECONDS / args.chunk_seconds
    )
    endpoint_detector = SilenceEndpointDetector(
        silence_chunks=silence_endpoint_chunk_count(args.chunk_seconds)
    )

    def on_audio(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        del frames, time_info
        if status:
            status_queue.put((logging.WARNING, f"Microphone status: {status}"))
        chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
        is_sentence_end = endpoint_detector.update(chunk)
        audio_queue.put_nowait((chunk, is_sentence_end))
        queued_frames = audio_queue.qsize()
        if (
            queued_frames >= audio_queue_warning_frames
            and not audio_queue_lag_warning.is_set()
        ):
            audio_queue_lag_warning.set()
            status_queue.put(
                (
                    logging.WARNING,
                    "ASR is behind live audio; buffering captured audio without dropping it.",
                )
            )
        elif (
            queued_frames <= audio_queue_recovery_frames
            and audio_queue_lag_warning.is_set()
        ):
            audio_queue_lag_warning.clear()
            status_queue.put((logging.INFO, "ASR audio queue has caught up"))

    LOGGER.info("Saving cumulative transcript to %s", transcript_path)
    LOGGER.info(
        "Audio configuration: chunk_frames=%d endpoint_silence_chunks=%d queue=unbounded",
        chunk_frames,
        endpoint_detector.silence_chunks_required,
    )
    print(
        "Normal words are written live. Number, currency, date, and time "
        "phrases are held until the next normal word, then formatted and written. "
        "Single-letter sequences are held and uppercased when the sequence ends. "
        "Press Ctrl+C to stop.",
        flush=True,
    )
    transcript_path.touch(exist_ok=True)
    with transcript_path.open("r+", encoding="utf-8") as transcript_file:
        transcript_file.seek(0, 2)
        if transcript_file.tell() > 0:
            transcript_file.write("\n")
            transcript_file.flush()
        transcript_writer = LiveTranscriptWriter(
            transcript_file,
            punctuation_model,
        )
        processed_frames = 0

        def process_next_audio_frame() -> None:
            nonlocal processed_frames
            audio, is_sentence_end = audio_queue.get()
            queued_frames = audio_queue.qsize()
            inference_started = time.perf_counter()
            text = recognizer.transcribe(audio)
            inference_seconds = time.perf_counter() - inference_started
            processed_frames += 1
            LOGGER.debug(
                "Audio frame %d: duration=%.3fs inference=%.3fs queued=%d (%.2fs) "
                "processed",
                processed_frames,
                len(audio) / args.sample_rate,
                inference_seconds,
                queued_frames,
                queued_frames * args.chunk_seconds,
            )
            if text:
                transcript_writer.append(text)
            if is_sentence_end:
                LOGGER.debug("Silence endpoint detected after frame %d", processed_frames)
                transcript_writer.finalize_sentence()

        try:
            with sd.InputStream(
                samplerate=args.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=chunk_frames,
                device=args.device,
                callback=on_audio,
            ):
                while True:
                    while not status_queue.empty():
                        level, message = status_queue.get()
                        LOGGER.log(level, "%s", message)

                    process_next_audio_frame()
        except KeyboardInterrupt:
            LOGGER.info("Stopping microphone; processing buffered audio")
            while not audio_queue.empty():
                process_next_audio_frame()
            LOGGER.info("Stopped")
            transcript_writer.finish()


if __name__ == "__main__":
    main()
