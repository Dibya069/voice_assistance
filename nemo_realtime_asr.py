#!/usr/bin/env python3
"""Live microphone transcription using a pretrained NVIDIA NeMo ASR model."""

from __future__ import annotations

import argparse
import calendar
import logging
import math
import queue
import re
import time
from pathlib import Path
from threading import Event
from typing import Any, Callable, TextIO

import numpy as np


LOGGER = logging.getLogger("nemo_realtime_asr")
TRANSCRIPTION_LOGGER = logging.getLogger("## TRANSCRIPTION ##")
MAX_TRANSCRIPTION_LOG_WORDS = 15
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
DEFAULT_MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
DEFAULT_CHUNK_SECONDS = 0.16
MIN_CHUNK_SECONDS = 0.08
SILENCE_ENDPOINT_SECONDS = 0.64
LOG_MEL_ZERO = -16.635
PUNCTUATION_MODEL = "oliverguhr/fullstop-punctuation-multilang-large"
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
SPOKEN_DIGIT_WORDS = {
    **{word: str(value) for word, value in NUMBER_WORDS.items() if value <= 9},
    "oh": "0",
    "o": "0",
}
TENS_WORDS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
NUMBER_SCALES = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
    "quadrillion": 1_000_000_000_000_000,
    "quintillion": 1_000_000_000_000_000_000,
}
NUMBER_SCALE_WORDS = set(NUMBER_SCALES) | {"hundred"}
PRESERVED_NUMBER_SCALES = {"million", "billion", "trillion"}
NUMBER_CONNECTORS = {"and", "point", "decimal", "minus", "negative", "a"}
NUMBER_WORD_SET = (
    set(NUMBER_WORDS)
    | set(TENS_WORDS)
    | set(NUMBER_SCALES)
    | {"hundred", "oh", "o"}
    | NUMBER_CONNECTORS
)
NUMBER_TOKEN_RE = re.compile(r"[a-z]+", re.IGNORECASE)
CURRENCY_SYMBOLS = {
    "dollar": "$",
    "dollars": "$",
    "buck": "$",
    "bucks": "$",
    "euro": "€",
    "euros": "€",
    "pound": "£",
    "pounds": "£",
    "rupee": "₹",
    "rupees": "₹",
    "yen": "¥",
}
MONTH_NUMBER_BY_NAME = {
    month.casefold(): index
    for index, month in enumerate(calendar.month_name)
    if month
}
MONTH_NUMBER_BY_NAME.update(
    {
        month.casefold(): index
        for index, month in enumerate(calendar.month_abbr)
        if month
    }
)
ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
}
ORDINAL_SUFFIXES = {
    1: "st",
    2: "nd",
    3: "rd",
}
YEAR_CENTURY_WORDS = {"eighteen": 18, "nineteen": 19, "twenty": 20}
YEAR_CONTEXT_WORDS = {
    "between",
    "during",
    "from",
    "in",
    "release",
    "releases",
    "since",
    "until",
    "year",
    "years",
}
TIME_SUFFIX_WORDS = {"am", "pm", "a", "p", "m"}
CURRENCY_WORD_SET = set(CURRENCY_SYMBOLS) | {"cent", "cents"}
NUMBER_SEGMENT_WORDS = (
    set(NUMBER_WORDS)
    | set(TENS_WORDS)
    | set(NUMBER_SCALES)
    | {"hundred", "oh"}
    | CURRENCY_WORD_SET
    | set(MONTH_NUMBER_BY_NAME)
    | set(ORDINAL_WORDS)
    | {"am", "pm"}
    | {"percent", "percentage", "plus"}
)
ASR_NUMBER_FRAGMENT_WORDS = {"teen", "eenth", "teenth"}
MONTH_WORD_SET = set(MONTH_NUMBER_BY_NAME)
ORDINAL_WORD_SET = set(ORDINAL_WORDS)
AUDIO_QUEUE_WARNING_SECONDS = 2.0
AUDIO_QUEUE_RECOVERY_SECONDS = 0.5
LIVE_TRANSCRIPT_TOKEN_RE = re.compile(r"\s+|[^\s]+")
SINGLE_LETTER_TOKEN_RE = re.compile(r"([A-Za-z])([.,!?;:]*)")
SPOKEN_LETTER_SEQUENCE_RE = re.compile(r"(?<!\w)([A-Za-z](?:\s+[A-Za-z])+)(?!\w)")
NOUN_TAGS = {"NN", "NNS", "NNP", "NNPS"}
ADJECTIVE_TAGS = {"JJ", "JJR", "JJS"}
ENTITY_HEADS = {
    "agency",
    "app",
    "brand",
    "business",
    "company",
    "firm",
    "group",
    "organization",
    "platform",
    "product",
    "service",
    "site",
    "startup",
    "team",
}
LOCATION_PREPOSITIONS = {
    "across",
    "around",
    "at",
    "from",
    "in",
    "into",
    "near",
    "on",
    "through",
    "to",
    "within",
}
LOCATION_ENTITY_TAGS = NOUN_TAGS | {"VB", "VBG", "VBN"}
PERSON_CUES = {"by", "from", "met", "saw", "spoke", "talked", "to", "told", "with"}
CURRENCY_DIGIT_RE = re.compile(r"[$€£₹¥]?\d+(?:[,.]\d+)*")
CURRENCY_AMOUNT_RE = re.compile(
    r"(?P<amount>\d[\d,]*(?:\.\d+)?)\s+"
    r"(?P<currency>dollars?|bucks?|euros?|pounds?|rupees?|yen)\b"
    r"(?:\s+and\s+(?P<cents>\d+)\s+cents?\b)?",
    re.IGNORECASE,
)
SCALED_CURRENCY_AMOUNT_RE = re.compile(
    r"(?P<amount>\d[\d,]*(?:\.\d+)?\s+(?:million|billion|trillion)"
    r"(?:\s+\d[\d,]*(?:\.\d+)?(?:\s+(?:million|billion|trillion))?)*)\s+"
    r"(?P<currency>dollars?|bucks?|euros?|pounds?|rupees?|yen)\b",
    re.IGNORECASE,
)
CENT_AMOUNT_RE = re.compile(r"(?<![\w$])(?P<cents>\d+)\s+cents?\b", re.IGNORECASE)
DATE_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:st|nd|rd|th)?", re.IGNORECASE)
TIME_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?::\d+)?", re.IGNORECASE)
TIME_MARKER_RE = re.compile(r"(?<!\w)(?P<marker>a\.?m|p\.?m)(?!\w)", re.IGNORECASE)
MIXED_TENS_DIGIT_RE = re.compile(
    r"\b(?P<tens>twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"\s+(?P<unit>[1-9])\b",
    re.IGNORECASE,
)
def log_transcription_text(logger: logging.Logger, text: str) -> None:
    if text:
        logger.info("%s", text)


class TranscriptAppendingStreamHandler(logging.StreamHandler):
    def __init__(self, stream: TextIO | None = None) -> None:
        super().__init__(stream)
        self._transcription_line_open = False
        self._transcription_line_words = 0
        self._inside_transcription_word = False
        self._prefix_formatter = logging.Formatter(
            "%(asctime)s %(levelname)-8s %(name)s:",
            datefmt=LOG_DATE_FORMAT,
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name == TRANSCRIPTION_LOGGER.name:
                self._emit_transcription(record)
                return

            self._end_transcription_line()
            super().emit(record)
        except Exception:
            self.handleError(record)

    def _emit_transcription(self, record: logging.LogRecord) -> None:
        for character in record.getMessage():
            if character.isspace():
                if self._transcription_line_open:
                    self.stream.write(" ")
                self._inside_transcription_word = False
                continue

            if not self._inside_transcription_word:
                if (
                    self._transcription_line_words
                    >= MAX_TRANSCRIPTION_LOG_WORDS
                ):
                    self._end_transcription_line()
                if not self._transcription_line_open:
                    self.stream.write(f"{self._prefix_formatter.format(record)} ")
                    self._transcription_line_open = True
                self._transcription_line_words += 1
                self._inside_transcription_word = True
            self.stream.write(character)
        self.flush()

    def _end_transcription_line(self) -> None:
        if self._transcription_line_open:
            self.stream.write(self.terminator)
            self.flush()
        self._transcription_line_open = False
        self._transcription_line_words = 0
        self._inside_transcription_word = False

    def end_transcription_line(self) -> None:
        self._end_transcription_line()

    def close(self) -> None:
        self._end_transcription_line()
        super().close()


def end_transcription_log_line() -> None:
    for handler in logging.getLogger().handlers:
        if isinstance(handler, TranscriptAppendingStreamHandler):
            handler.end_transcription_line()


def format_spoken_letter_sequences(text: str) -> str:
    text = SPOKEN_LETTER_SEQUENCE_RE.sub(
        lambda match: re.sub(r"\s+", "", match.group(1)).upper(), text
    )
    return re.sub(
        r"\b(letter|character|symbol)\s+([a-z])\b",
        lambda match: f"{match.group(1)} {match.group(2).upper()}",
        text,
        flags=re.IGNORECASE,
    )


def create_audio_queue() -> queue.Queue[tuple[np.ndarray, bool]]:
    return queue.Queue()


def _parse_under_hundred(words: list[str], start: int) -> tuple[int, int] | None:
    word = words[start]
    if word in NUMBER_WORDS:
        return NUMBER_WORDS[word], start + 1
    if word in TENS_WORDS:
        value = TENS_WORDS[word]
        next_index = start + 1
        if next_index < len(words) and words[next_index] in NUMBER_WORDS:
            unit = NUMBER_WORDS[words[next_index]]
            if 1 <= unit <= 9:
                value += unit
                next_index += 1
        return value, next_index
    return None


def _parse_under_thousand(words: list[str], start: int) -> tuple[int, int] | None:
    if start >= len(words):
        return None

    unit = 1 if words[start] == "a" else NUMBER_WORDS.get(words[start])
    if unit is not None and 1 <= unit <= 9 and start + 1 < len(words):
        if words[start + 1] == "hundred":
            value = unit * 100
            next_index = start + 2
            if next_index < len(words) and words[next_index] == "and":
                next_index += 1
                if next_index == len(words):
                    return None
                remainder = _parse_under_hundred(words, next_index)
                if remainder is None:
                    return None
                remainder_value, next_index = remainder
                value += remainder_value
            elif next_index < len(words):
                remainder = _parse_under_hundred(words, next_index)
                if remainder is not None:
                    remainder_value, next_index = remainder
                    value += remainder_value
            return value, next_index

    return _parse_under_hundred(words, start)


def _parse_integer_words(words: list[str]) -> int | None:
    if not words:
        return None

    total = 0
    previous_scale = float("inf")
    index = 0
    while index < len(words):
        if words[index] == "and":
            if total == 0:
                return None
            index += 1
            if index == len(words):
                return None

        group = _parse_under_thousand(words, index)
        if group is None:
            return None
        group_value, index = group
        if index == len(words):
            return total + group_value

        scale = NUMBER_SCALES.get(words[index])
        if scale is None or scale >= previous_scale or group_value == 0:
            return None
        total += group_value * scale
        previous_scale = scale
        index += 1

    return total


def _parse_spoken_number(words: list[str]) -> str | None:
    negative = words[0] in {"minus", "negative"}
    if negative:
        words = words[1:]
    if not words:
        return None

    decimal_indices = [i for i, word in enumerate(words) if word in {"point", "decimal"}]
    if len(decimal_indices) > 1:
        return None

    if decimal_indices:
        decimal_index = decimal_indices[0]
        integer_words = words[:decimal_index]
        fraction_words = words[decimal_index + 1 :]
        if not fraction_words:
            return None
        integer_value = _parse_integer_words(integer_words) if integer_words else 0
        if integer_value is None:
            return None

        if all(word in NUMBER_WORDS and NUMBER_WORDS[word] <= 9 for word in fraction_words):
            fraction = "".join(str(NUMBER_WORDS[word]) for word in fraction_words)
        else:
            fraction_value = _parse_integer_words(fraction_words)
            if fraction_value is None:
                return None
            fraction = str(fraction_value)
        result = f"{integer_value}.{fraction}"
    else:
        integer_value = _parse_integer_words(words)
        if integer_value is None:
            if len(words) < 2 or not all(
                (word == "oh" or word in NUMBER_WORDS and NUMBER_WORDS[word] <= 9)
                for word in words
            ):
                return None
            result = "".join(
                "0" if word == "oh" else str(NUMBER_WORDS[word]) for word in words
            )
        else:
            result = str(integer_value)

    if negative and result != "0":
        result = f"-{result}"
    return result


def _parse_grouped_spoken_integer(words: list[str]) -> int | None:
    value = _parse_integer_words(words)
    if value is not None:
        return value

    for split_index in range(1, len(words)):
        leading = _parse_integer_words(words[:split_index])
        trailing = _parse_integer_words(words[split_index:])
        if (
            leading is not None
            and 1 <= leading <= 99
            and trailing is not None
            and 0 <= trailing <= 99
        ):
            return leading * 100 + trailing
    return None


def _format_spoken_number_with_digit_suffix(words: list[str]) -> str | None:
    for split_index in range(len(words) - 4, 1, -1):
        prefix_words = words[:split_index]
        suffix_words = words[split_index:]
        if not any(
            word in TENS_WORDS or word in NUMBER_SCALES or word == "hundred"
            for word in prefix_words
        ):
            continue
        prefix_value = _parse_grouped_spoken_integer(prefix_words)
        if prefix_value is None or not all(
            word in SPOKEN_DIGIT_WORDS for word in suffix_words
        ):
            continue
        suffix_digits = "".join(SPOKEN_DIGIT_WORDS[word] for word in suffix_words)
        return f"{prefix_value:,} {suffix_digits}"
    return None


def _parse_spoken_grouped_amount(words: list[str]) -> str | None:
    for split_index in range(len(words) - 1, 0, -1):
        cents_words = words[split_index:]
        if len(cents_words) > 2:
            continue
        whole = _parse_grouped_spoken_integer(words[:split_index])
        cents = _parse_integer_words(cents_words)
        if (
            cents is None
            and len(cents_words) == 2
            and cents_words[0] in {"oh", "zero"}
            and cents_words[1] in NUMBER_WORDS
            and NUMBER_WORDS[cents_words[1]] <= 9
        ):
            cents = NUMBER_WORDS[cents_words[1]]
        explicit_leading_zero = (
            len(cents_words) == 2 and cents_words[0] in {"oh", "zero"}
        )
        if (
            whole is not None
            and whole >= 100
            and cents is not None
            and (10 <= cents <= 99 or explicit_leading_zero)
        ):
            return f"{whole:,}.{cents:02d}"
    return None


def _format_spoken_digit_sequence(words: list[str]) -> str | None:
    if len(words) < 2:
        return None

    if words[0] == "ten" and len(words) >= 3 and all(
        word in SPOKEN_DIGIT_WORDS for word in words[1:]
    ):
        digits = "".join(SPOKEN_DIGIT_WORDS[word] for word in words[1:])
        return f"10 {digits}"
    if words[-1] == "ten" and len(words) >= 3 and all(
        word in SPOKEN_DIGIT_WORDS for word in words[:-1]
    ):
        digits = "".join(SPOKEN_DIGIT_WORDS[word] for word in words[:-1])
        return f"{digits}10"
    if all(word in SPOKEN_DIGIT_WORDS for word in words):
        return "".join(SPOKEN_DIGIT_WORDS[word] for word in words)
    return None


def _format_spoken_number_group(words: list[str]) -> str | None:
    while words and words[0] == "and":
        words = words[1:]
    if not words:
        return ""

    digit_sequence = _format_spoken_digit_sequence(words)
    if digit_sequence is not None:
        return digit_sequence

    number = _parse_spoken_number(words)
    if number is None:
        number_with_digit_suffix = _format_spoken_number_with_digit_suffix(words)
        if number_with_digit_suffix is not None:
            return number_with_digit_suffix
        amount = _parse_spoken_grouped_amount(words)
        if amount is not None:
            return amount
        grouped_integer = _parse_grouped_spoken_integer(words)
        if grouped_integer is not None:
            number = str(grouped_integer)
    if number is None:
        return None

    is_digit_sequence = len(words) > 1 and all(
        word == "oh" or word in NUMBER_WORDS and NUMBER_WORDS[word] <= 9
        for word in words
    )
    return number if is_digit_sequence else _format_number_value(number)


def _format_spoken_scale_phrase(words: list[str]) -> str | None:
    parts: list[str] = []
    number_words: list[str] = []
    for word in words:
        if word in PRESERVED_NUMBER_SCALES:
            formatted_number = _format_spoken_number_group(number_words)
            if formatted_number is None:
                return None
            if formatted_number:
                parts.append(formatted_number)
            parts.append(word)
            number_words = []
        else:
            number_words.append(word)

    formatted_number = _format_spoken_number_group(number_words)
    if formatted_number is None:
        return None
    if formatted_number:
        parts.append(formatted_number)
    return " ".join(parts)


def _format_number_value(value: str) -> str:
    from decimal import Decimal

    number = Decimal(value)
    if number == number.to_integral_value():
        return f"{int(number):,}"
    return f"{number.normalize():,f}"


def _parse_spoken_day(tokens: list[re.Match[str]], index: int) -> tuple[int, int] | None:
    if index >= len(tokens):
        return None

    word = tokens[index].group().casefold()
    numeric_day = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", word)
    if numeric_day:
        day = int(numeric_day.group(1))
        if (
            day in {8, 9}
            and index + 1 < len(tokens)
            and tokens[index + 1].group().casefold() in {"eenth", "teenth"}
        ):
            return day + 10, index + 2
        return day, index + 1
    if word in ORDINAL_WORDS:
        return ORDINAL_WORDS[word], index + 1
    if word in NUMBER_WORDS and 1 <= NUMBER_WORDS[word] <= 31:
        return NUMBER_WORDS[word], index + 1
    if word in TENS_WORDS and index + 1 < len(tokens):
        next_word = tokens[index + 1].group().casefold()
        unit = ORDINAL_WORDS.get(next_word, NUMBER_WORDS.get(next_word))
        value = TENS_WORDS[word] + unit if unit is not None and 1 <= unit <= 9 else 0
        if value:
            return value, index + 2
    return None


def _parse_spoken_year(words: list[str]) -> int | None:
    if len(words) == 1 and words[0].isdigit():
        year = int(words[0])
        return year if 1000 <= year <= 2999 else None

    if len(words) > 1 and words[0] in YEAR_CENTURY_WORDS:
        remainder = _parse_integer_words(words[1:])
        if remainder is not None and 0 <= remainder <= 99:
            return YEAR_CENTURY_WORDS[words[0]] * 100 + remainder

    year = _parse_integer_words(words)
    return year if year is not None and 1000 <= year <= 2999 else None


def _find_spoken_year(
    text: str, tokens: list[re.Match[str]], start_index: int
) -> tuple[int, int] | None:
    candidates: list[re.Match[str]] = []
    for index in range(start_index, min(start_index + 6, len(tokens))):
        token = tokens[index]
        if candidates:
            separator = text[candidates[-1].end() : token.start()]
            if not separator or any(char not in " \t\r\n-," for char in separator):
                break
        word = token.group().casefold()
        if not word.isdigit() and word not in NUMBER_WORD_SET:
            break
        candidates.append(token)

    for end_index in range(len(candidates), 0, -1):
        year = _parse_spoken_year(
            [token.group().casefold() for token in candidates[:end_index]]
        )
        if year is not None:
            return year, start_index + end_index
    return None


def format_spoken_years(text: str) -> str:
    tokens = list(DATE_TOKEN_RE.finditer(text))
    replacements: list[tuple[int, int, str]] = []
    index = 0
    while index < len(tokens):
        word = tokens[index].group().casefold()
        if word in {"eighteen", "nineteen"} and index + 1 < len(tokens):
            following_year = _find_spoken_year(text, tokens, index + 1)
            if following_year and 1900 <= following_year[0] <= 2099:
                year = 2000 + NUMBER_WORDS[word]
                replacements.append((tokens[index].start(), tokens[index].end(), str(year)))

        year_match = _find_spoken_year(text, tokens, index)
        if year_match is None:
            index += 1
            continue
        year, end_index = year_match
        words = [token.group().casefold() for token in tokens[index:end_index]]
        previous_word = tokens[index - 1].group().casefold() if index else ""
        is_year_form = (
            words[0] == "two"
            and "thousand" in words
            and (
                previous_word not in NUMBER_WORD_SET
                or previous_word in {"eighteen", "nineteen"}
            )
        )
        if words[0] in YEAR_CENTURY_WORDS and len(words) > 1:
            remainder = _parse_integer_words(words[1:])
            is_year_form = (
                remainder is not None
                and 10 <= remainder <= 99
                and (
                    words[1] in TENS_WORDS
                    or words[1] in NUMBER_WORDS
                    and NUMBER_WORDS[words[1]] >= 10
                )
            )
            if words[0] in {"eighteen", "nineteen"}:
                is_year_form = is_year_form and previous_word in YEAR_CONTEXT_WORDS
        if any(
            token.group().casefold() in CURRENCY_WORD_SET
            for token in tokens[end_index : end_index + 4]
        ):
            is_year_form = False
        number_run = [token.group().casefold() for token in tokens[index:]]
        number_run_end = 0
        while number_run_end < len(number_run):
            token = tokens[index + number_run_end]
            if number_run[number_run_end] not in NUMBER_WORD_SET:
                break
            if number_run_end:
                previous = tokens[index + number_run_end - 1]
                separator = text[previous.end() : token.start()]
                if not separator or any(
                    not (character.isspace() or character == "-")
                    for character in separator
                ):
                    break
            number_run_end += 1
        if _parse_spoken_grouped_amount(number_run[:number_run_end]) is not None:
            is_year_form = False
        if is_year_form and 1000 <= year <= 2999:
            replacements.append(
                (tokens[index].start(), tokens[end_index - 1].end(), str(year))
            )
            index = end_index
        else:
            index += 1

    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    return text


def _date_separator_is_valid(text: str, start: int, end: int) -> bool:
    separator = text[start:end]
    return all(char.isspace() or char in "-,." for char in separator)


def format_spoken_dates(text: str) -> str:
    tokens = list(DATE_TOKEN_RE.finditer(text))
    if not tokens:
        return text

    replacements: list[tuple[int, int, str]] = []
    for month_index, month_token in enumerate(tokens):
        month_number = MONTH_NUMBER_BY_NAME.get(month_token.group().casefold())
        if month_number is None:
            continue

        day_index = month_index + 1
        if (
            day_index < len(tokens)
            and tokens[day_index].group().casefold() == "the"
            and _date_separator_is_valid(text, month_token.end(), tokens[day_index].start())
        ):
            day_index += 1
        if day_index >= len(tokens) or not _date_separator_is_valid(
            text, tokens[day_index - 1].end(), tokens[day_index].start()
        ):
            continue

        parsed_day = _parse_spoken_day(tokens, day_index)
        if parsed_day is None:
            continue
        day, day_end = parsed_day
        year = None
        end_index = day_end
        if day_end < len(tokens):
            year_match = _find_spoken_year(text, tokens, day_end)
            if year_match is not None:
                year, end_index = year_match
        max_day = calendar.monthrange(year or 2000, month_number)[1]
        if not 1 <= day <= max_day:
            continue

        replacements.append(
            (
                month_token.start(),
                tokens[end_index - 1].end(),
                f"{calendar.month_name[month_number]} {day}"
                + (f", {year}" if year is not None else ""),
            )
        )

    index = 0
    while index < len(tokens):
        day_start_index = index + (
            1
            if tokens[index].group().casefold() == "the"
            and index + 1 < len(tokens)
            else 0
        )
        if day_start_index >= len(tokens):
            break
        parsed_day = _parse_spoken_day(tokens, day_start_index)
        if parsed_day is None:
            index += 1
            continue
        day, day_end = parsed_day
        if day_end >= len(tokens) or tokens[day_end].group().casefold() != "of":
            index += 1
            continue
        if not _date_separator_is_valid(
            text, tokens[day_end - 1].end(), tokens[day_end].start()
        ):
            index += 1
            continue
        month_index = day_end + 1
        if month_index >= len(tokens):
            index += 1
            continue
        month_number = MONTH_NUMBER_BY_NAME.get(tokens[month_index].group().casefold())
        if month_number is None or not _date_separator_is_valid(
            text, tokens[day_end].end(), tokens[month_index].start()
        ):
            index += 1
            continue

        year = None
        end_index = month_index + 1
        if end_index < len(tokens):
            year_match = _find_spoken_year(text, tokens, end_index)
            if year_match is not None:
                year, end_index = year_match
        max_day = calendar.monthrange(year or 2000, month_number)[1]
        if 1 <= day <= max_day:
            replacements.append(
                (
                    tokens[index].start(),
                    tokens[end_index - 1].end(),
                    f"{calendar.month_name[month_number]} {day}"
                    + (f", {year}" if year is not None else ""),
                )
            )
            index = end_index
        else:
            index += 1

    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _parse_time_hour(word: str) -> int | None:
    if word.isdigit():
        return int(word)
    return _parse_integer_words([word])


def _parse_time_minute(words: list[str]) -> int | None:
    if all(word.isdigit() for word in words):
        value = int("".join(words))
    elif all(
        word in {"oh", "o"}
        or word in NUMBER_WORDS and 0 <= NUMBER_WORDS[word] <= 9
        for word in words
    ):
        value = int(
            "".join(
                "0" if word in {"oh", "o"} else str(NUMBER_WORDS[word])
                for word in words
            )
        )
    else:
        value = _parse_integer_words(words)
        if value is None:
            return None
    return value if 0 <= value <= 59 else None


def _parse_spoken_time(words: list[str]) -> tuple[int, int | None] | None:
    if not words:
        return None
    if (
        len(words) == 2
        and re.fullmatch(r"\d{2}", words[0])
        and words[1] == "teen"
    ):
        hour = int(words[0][0])
        minute = 10 + int(words[0][1])
        if 1 <= hour <= 12:
            return hour, minute
    if len(words) == 1 and ":" in words[0]:
        hour_text, minute_text = words[0].split(":", 1)
        if hour_text.isdigit() and minute_text.isdigit():
            hour, minute = int(hour_text), int(minute_text)
            if 1 <= hour <= 12 and 0 <= minute <= 59:
                return hour, minute
        return None

    hour = _parse_time_hour(words[0])
    if hour is None or not 1 <= hour <= 12:
        return None
    if len(words) == 1:
        return hour, None
    if len(words) > 4:
        return None
    minute = _parse_time_minute(words[1:])
    return (hour, minute) if minute is not None else None


def format_spoken_times(text: str) -> str:
    replacements: list[tuple[int, int, str]] = []
    tokens = list(TIME_TOKEN_RE.finditer(text))
    for marker in TIME_MARKER_RE.finditer(text):
        preceding = [
            token
            for token in tokens
            if token.end() <= marker.start()
            and (
                token.group().casefold() in NUMBER_WORD_SET
                or token.group().casefold() == "teen"
                or token.group().isdigit()
                or ":" in token.group()
            )
        ]
        if not preceding:
            continue

        contiguous: list[re.Match[str]] = []
        right_edge = marker.start()
        for token in reversed(preceding[-4:]):
            separator = text[token.end() : right_edge]
            if any(not (char.isspace() or char == "-") for char in separator):
                break
            contiguous.append(token)
            right_edge = token.start()
        contiguous.reverse()

        parsed: tuple[int, int | None] | None = None
        start_token: re.Match[str] | None = None
        for count in range(len(contiguous), 0, -1):
            candidate = contiguous[-count:]
            parsed = _parse_spoken_time(
                [token.group().casefold() for token in candidate]
            )
            if parsed is not None:
                start_token = candidate[0]
                break
        if parsed is None or start_token is None:
            continue

        hour, minute = parsed
        formatted_time = f"{hour}:{minute:02d}" if minute is not None else str(hour)
        replacements.append(
            (
                start_token.start(),
                marker.end(),
                f"{formatted_time} {marker.group('marker').replace('.', '').upper()}",
            )
        )

    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _capitalize_identifier_letters(text: str) -> str:
    text = re.sub(r"(?<!\w)([a-z])(?=\s+\d)", lambda match: match.group(1).upper(), text)
    return re.sub(
        r"(?<=\d)(\s+)([a-z])(?!\w)",
        lambda match: match.group(1) + match.group(2).upper(),
        text,
    )


def format_spoken_values(text: str) -> str:
    text = format_spoken_letter_sequences(text)
    text = format_spoken_dates(text)
    text = format_spoken_times(text)
    text = format_spoken_years(text)
    text = format_spoken_phone_words(text)
    text = format_spoken_numbers(text)
    text = format_spoken_ordinals(text)
    text = format_standalone_years(text)
    text = format_spoken_percentages(text)
    text = format_spoken_phone_numbers(text)
    return _capitalize_identifier_letters(text)


def format_spoken_numbers(text: str) -> str:
    text = MIXED_TENS_DIGIT_RE.sub(
        lambda match: str(
            TENS_WORDS[match.group("tens").casefold()] + int(match.group("unit"))
        ),
        text,
    )
    tokens = list(NUMBER_TOKEN_RE.finditer(text))
    if not tokens:
        return text

    replacements: list[tuple[int, int, str]] = []
    index = 0
    while index < len(tokens):
        if tokens[index].group().lower() not in NUMBER_WORD_SET:
            index += 1
            continue
        if tokens[index].group().lower() == "and":
            index += 1
            continue

        end_index = index + 1
        while end_index < len(tokens):
            previous, current = tokens[end_index - 1], tokens[end_index]
            separator = text[previous.end() : current.start()]
            previous_word = previous.group().lower()
            current_word = current.group().lower()
            if (
                current_word not in NUMBER_WORD_SET
                or not (separator.isspace() or separator == "-")
            ):
                break
            if current_word == "and" and (
                previous_word not in NUMBER_SCALE_WORDS
                or end_index + 1 == len(tokens)
                or tokens[end_index + 1].group().lower() not in NUMBER_WORD_SET
            ):
                break
            end_index += 1

        words = [token.group().lower() for token in tokens[index:end_index]]
        digit_sequence = _format_spoken_digit_sequence(words)
        if digit_sequence is not None:
            replacements.append(
                (
                    tokens[index].start(),
                    tokens[end_index - 1].end(),
                    digit_sequence,
                )
            )
            index = end_index
            continue

        if any(word in PRESERVED_NUMBER_SCALES for word in words):
            formatted_scale_phrase = _format_spoken_scale_phrase(words)
            if formatted_scale_phrase is not None:
                replacements.append(
                    (
                        tokens[index].start(),
                        tokens[end_index - 1].end(),
                        formatted_scale_phrase,
                    )
                )
                index = end_index
                continue

        following_text = text[tokens[end_index - 1].end() :]
        followed_by_meridiem = re.match(
            r"\s+(?:a\.?m|p\.?m)\b", following_text, re.IGNORECASE
        )
        number = _parse_spoken_number(words)
        if number is None:
            number_with_digit_suffix = _format_spoken_number_with_digit_suffix(words)
            if number_with_digit_suffix is not None:
                replacements.append(
                    (
                        tokens[index].start(),
                        tokens[end_index - 1].end(),
                        number_with_digit_suffix,
                    )
                )
                index = end_index
                continue
        if number is None and not followed_by_meridiem:
            amount = _parse_spoken_grouped_amount(words)
            if amount is not None:
                replacements.append(
                    (tokens[index].start(), tokens[end_index - 1].end(), amount)
                )
                index = end_index
                continue

        if number is None:
            grouped_integer = _parse_grouped_spoken_integer(words)
            if grouped_integer is not None:
                number = str(grouped_integer)
        if number is not None:
            is_digit_sequence = len(words) > 1 and all(
                word == "oh" or word in NUMBER_WORDS and NUMBER_WORDS[word] <= 9
                for word in words
            )
            replacement = number if is_digit_sequence else _format_number_value(number)
            replacements.append(
                (tokens[index].start(), tokens[end_index - 1].end(), replacement)
            )
        index = end_index

    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    return text


def ordinal_suffix(value: int) -> str:
    if 10 <= value % 100 <= 20:
        return "th"
    return ORDINAL_SUFFIXES.get(value % 10, "th")


def ordinals_compound_replacement(match: re.Match[str]) -> str:
    unit_value = ORDINAL_WORDS[match.group("unit").casefold()]
    if unit_value < 10:
        value = TENS_WORDS[match.group("tens").casefold()] + unit_value
    else:
        value = unit_value
    return f"{value}{ordinal_suffix(value)}"


def format_spoken_ordinals(text: str) -> str:
    ordinal_unit_words = "|".join(
        sorted(ORDINAL_WORDS, key=len, reverse=True)
    )
    text = re.sub(
        rf"\b(?P<tens>twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
        rf"\s+(?P<unit>{ordinal_unit_words})\b",
        lambda match: ordinals_compound_replacement(match),
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        rf"\b(?P<base>\d{{1,2}})\s+(?P<unit>{ordinal_unit_words})\b",
        lambda match: (
            str(
                int(match.group("base"))
                + ORDINAL_WORDS[match.group("unit").casefold()]
            )
            + ordinal_suffix(
                int(match.group("base"))
                + ORDINAL_WORDS[match.group("unit").casefold()]
            )
        )
        if int(match.group("base")) >= 20
        else str(int(match.group("base"))),
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        rf"\b(?P<ordinal>{ordinal_unit_words})\b",
        lambda match: (
            str(ORDINAL_WORDS[match.group("ordinal").casefold()])
            + ordinal_suffix(ORDINAL_WORDS[match.group("ordinal").casefold()])
        ),
        text,
        flags=re.IGNORECASE,
    )
    return text


def format_standalone_years(text: str) -> str:
    return re.sub(
        r"\b([12]),(\d{3})\b",
        lambda match: (
            match.group(1) + match.group(2)
            if int(match.group(1) + match.group(2)) >= 1900
            and int(match.group(1) + match.group(2)) <= 2999
            else match.group(0)
        ),
        text,
    )


def format_spoken_percentages(text: str) -> str:
    return re.sub(
        r"\b(?P<number>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)"
        r"\s+(?P<label>percent|percentage)\b",
        lambda match: f"{match.group('number')}%",
        text,
        flags=re.IGNORECASE,
    )


def format_spoken_phone_numbers(text: str) -> str:
    def format_phone(match: re.Match[str]) -> str:
        return _format_phone_digits(re.sub(r"\D", "", match.group("number")), match.group(0))

    return re.sub(
        r"\b(?:plus|plu\s*s)\b\s*"
        r"(?P<number>[0-9][0-9\s().-]*[0-9])",
        format_phone,
        text,
        flags=re.IGNORECASE,
    )


def _format_phone_digits(digits: str, original: str) -> str:
    if len(digits) == 12 and digits.startswith("91"):
        return f"+91 {digits[2:7]} {digits[7:]}"
    if len(digits) == 12 and digits.startswith("44"):
        return f"+44 {digits[2:4]} {digits[4:8]} {digits[8:]}"
    if digits.startswith("1") and len(digits) >= 10:
        local_number = digits[1:]
        if len(local_number) >= 7:
            return f"+1 {local_number[:3]} {local_number[3:6]} {local_number[6:]}"
    if len(digits) >= 10:
        return "+" + digits
    return original


def format_spoken_phone_words(text: str) -> str:
    digit_words = {
        **{word: str(value) for word, value in NUMBER_WORDS.items() if value <= 9},
        "oh": "0",
        "o": "0",
    }
    spoken_digits = "|".join(sorted(digit_words, key=len, reverse=True))
    pattern = re.compile(
        rf"\bplus\s+(?P<number>(?:{spoken_digits}|hundred)"
        rf"(?:\s+(?:{spoken_digits}|hundred)){{5,15}})\b",
        re.IGNORECASE,
    )

    def replace_phone(match: re.Match[str]) -> str:
        words = match.group("number").casefold().split()
        digits = ""
        index = 0
        if (
            len(words) >= 3
            and words[0] == "one"
            and words[1] == "eight"
            and words[2] == "hundred"
        ):
            digits = "1800"
            index = 3
        while index < len(words):
            word = words[index]
            if word == "hundred":
                return match.group(0)
            digits += digit_words[word]
            index += 1
        return _format_phone_digits(digits, match.group(0))

    return pattern.sub(replace_phone, text)


def _format_currency_amount(match: re.Match[str]) -> str:
    from decimal import Decimal

    amount = Decimal(match.group("amount").replace(",", ""))
    cents = match.group("cents")
    if cents is not None:
        amount += Decimal(cents) / 100

    currency = match.group("currency").lower()
    symbol = CURRENCY_SYMBOLS[currency]
    if symbol == "¥" and cents is None:
        formatted_amount = _format_number_value(str(amount))
    elif cents is not None or amount != amount.to_integral_value():
        formatted_amount = f"{amount:,.2f}"
    else:
        formatted_amount = f"{int(amount):,}"
    return f"{symbol}{formatted_amount}"


def format_spoken_currency(text: str) -> str:
    text = SCALED_CURRENCY_AMOUNT_RE.sub(
        lambda match: (
            f"{CURRENCY_SYMBOLS[match.group('currency').lower()]}"
            f"{match.group('amount')}"
        ),
        text,
    )
    text = CURRENCY_AMOUNT_RE.sub(_format_currency_amount, text)
    return CENT_AMOUNT_RE.sub(lambda match: f"{int(match.group('cents'))}¢", text)


def format_numbers_and_currency(text: str) -> str:
    return format_spoken_currency(format_spoken_values(text))


def _is_number_segment_start(token: str) -> bool:
    word = token.strip(".,!?;:\"'()[]{}").lower()
    if (
        CURRENCY_DIGIT_RE.fullmatch(word)
        or re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)", word)
        or re.fullmatch(r"\d{1,2}:\d{2}", word)
        or word in {"plus", "plu", "percent", "percentage"}
    ):
        return True
    parts = word.split("-")
    if word and all(part in NUMBER_SEGMENT_WORDS for part in parts):
        return True
    return word in {"minus", "negative", "point", "decimal", "a"}


def _is_structured_fragment_candidate(text: str) -> bool:
    word = text.strip(".,!?;:\"'()[]{}").casefold()
    if not word:
        return False
    if word[0].isdigit():
        return True
    return any(
        candidate.startswith(word)
        for candidate in NUMBER_SEGMENT_WORDS | ASR_NUMBER_FRAGMENT_WORDS
    )


def _is_number_segment_continuation(token: str) -> bool:
    word = token.strip(".,!?;:\"'()[]{}").lower()
    if word == "o":
        return True
    if _is_number_segment_start(word):
        return True
    parts = word.split("-")
    return bool(word) and all(part in NUMBER_SEGMENT_WORDS | NUMBER_CONNECTORS for part in parts)


def _is_date_segment_continuation(token: str, pending_text: str) -> bool:
    word = token.strip(".,!?;:\"'()[]{}").lower()
    pending_words = [
        token.group().casefold() for token in DATE_TOKEN_RE.finditer(pending_text)
    ]
    if word in {"eenth", "teenth"}:
        month_indexes = [
            index
            for index, pending_word in enumerate(pending_words)
            if pending_word in MONTH_WORD_SET
        ]
        return bool(
            month_indexes
            and pending_words[month_indexes[-1] + 1 :] in (["8"], ["9"])
        )
    if word == "the":
        return any(pending_word in MONTH_WORD_SET for pending_word in pending_words)
    if word == "of":
        return any(
            date_word in ORDINAL_WORD_SET
            or re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)", date_word)
            for date_word in pending_words
        )
    return False


def _is_time_suffix_continuation(token: str, pending_text: str) -> bool:
    word = token.strip(".,!?;:\"'()[]{}").lower()
    if word == "teen":
        return bool(re.fullmatch(r"\d{2}", pending_text.strip()))
    pending_words = NUMBER_TOKEN_RE.findall(pending_text.lower())
    if not pending_words:
        return False
    if word in {"a", "p"}:
        return pending_words[-1] in NUMBER_WORD_SET
    return word == "m" and pending_words[-1] in {"a", "p"}


def _number_segment_allows_and(text: str) -> bool:
    words = NUMBER_TOKEN_RE.findall(text.lower())
    return bool(words) and words[-1] in NUMBER_SCALE_WORDS | CURRENCY_WORD_SET


def finalize_transcript_sentence(
    transcript_file: TextIO,
    start_offset: int,
    text: str,
    punctuation_model: Any,
) -> str:
    normalized_text = format_spoken_values(text.strip())
    punctuated_text = punctuation_model.restore_punctuation(normalized_text)
    if not punctuated_text.strip():
        raise RuntimeError("Punctuation model returned empty text for a non-empty sentence.")
    punctuated_text = format_spoken_currency(punctuated_text)
    transcript_file.seek(start_offset)
    transcript_file.write(punctuated_text)
    transcript_file.truncate()
    transcript_file.flush()
    return punctuated_text


class LiveTranscriptWriter:
    def __init__(
        self,
        transcript_file: TextIO,
        punctuation_model: Any,
    ) -> None:
        self.transcript_file = transcript_file
        self.punctuation_model = punctuation_model
        self.session_has_text = False
        self.needs_sentence_separator = False
        self.sentence_start_offset: int | None = None
        self.sentence_text = ""
        self.committed_sentence_text = ""
        self.pending_number_text = ""
        self.pending_letter_text = ""
        self.pending_fragment = ""

    def append(self, text: str) -> None:
        if not text:
            return
        text = self.pending_fragment + text
        self.pending_fragment = ""
        if text and not text[-1].isspace():
            last_space = max(
                (index for index, character in enumerate(text) if character.isspace()),
                default=-1,
            )
            trailing_fragment = text[last_space + 1 :]
            if _is_structured_fragment_candidate(trailing_fragment):
                self.pending_fragment = trailing_fragment
                text = text[: last_space + 1]
        self._append_complete_text(text)

    def _append_complete_text(self, text: str) -> None:
        if not text:
            return
        self.sentence_text += text

        for match in LIVE_TRANSCRIPT_TOKEN_RE.finditer(text):
            token = match.group()
            if token.isspace():
                if self.pending_number_text:
                    self.pending_number_text += token
                elif self.pending_letter_text:
                    self.pending_letter_text += token
                else:
                    self._write_live_text(token)
                continue

            if self.pending_number_text:
                token_word = token.strip(".,!?;:\"'()[]{}").lower()
                if token_word == "and" and not _number_segment_allows_and(
                    self.pending_number_text
                ):
                    self._flush_number_text()
                    self._write_live_text(token)
                    continue
                if _is_number_segment_continuation(
                    token
                ) or _is_date_segment_continuation(
                    token, self.pending_number_text
                ) or _is_time_suffix_continuation(
                    token, self.pending_number_text
                ):
                    self.pending_number_text += token
                    continue
                self._flush_number_text()

            letter_match = SINGLE_LETTER_TOKEN_RE.fullmatch(token)
            if self.pending_letter_text:
                if letter_match:
                    self.pending_letter_text += token
                    if letter_match.group(2):
                        self._flush_letter_text()
                    continue
                if (
                    self.pending_letter_text.strip().lower() == "a"
                    and _is_number_segment_start(token)
                ):
                    self.pending_number_text = self.pending_letter_text + token
                    self.pending_letter_text = ""
                    continue
                self._flush_letter_text(identifier_context=_is_number_segment_start(token))
            if letter_match:
                self.pending_letter_text = token
                if letter_match.group(2):
                    self._flush_letter_text()
                continue

            if _is_number_segment_start(token):
                self.pending_number_text = token
            else:
                self._write_live_text(token)

    def finalize_sentence(self) -> str | None:
        if self.pending_fragment:
            pending_fragment = self.pending_fragment
            self.pending_fragment = ""
            self._append_complete_text(pending_fragment)
        if not self.sentence_text.strip():
            return None

        self._flush_number_text()
        self._flush_letter_text()
        if self.sentence_start_offset is None:
            raise RuntimeError("Transcript sentence has no output position.")

        formatted_text = finalize_transcript_sentence(
            self.transcript_file,
            self.sentence_start_offset,
            self.sentence_text,
            self.punctuation_model,
        )
        end_transcription_log_line()
        LOGGER.debug("Finalized sentence after silence")
        self.sentence_text = ""
        self.committed_sentence_text = ""
        self.sentence_start_offset = None
        self.needs_sentence_separator = True
        return formatted_text

    def finish(self) -> None:
        self.finalize_sentence()
        if self.session_has_text:
            self.transcript_file.write("\n")
            self.transcript_file.flush()

    def _flush_number_text(self) -> None:
        if not self.pending_number_text:
            return
        pending_text = self.pending_number_text
        formatted_text = format_numbers_and_currency(pending_text)
        LOGGER.debug("Formatted structured numeric or currency phrase")
        self.pending_number_text = ""
        self._write_live_text(formatted_text)

    def _flush_letter_text(self, identifier_context: bool = False) -> None:
        if not self.pending_letter_text:
            return
        pending_text = self.pending_letter_text
        self.pending_letter_text = ""
        letters = re.findall(r"[A-Za-z]", pending_text)
        trailing_space = pending_text[len(pending_text.rstrip()):]
        punctuation_match = re.search(r"([.,!?;:]+)\s*$", pending_text)
        punctuation = punctuation_match.group(1) if punctuation_match else ""

        if len(letters) > 1:
            formatted_text = "".join(letters).upper() + punctuation + trailing_space
        elif (
            re.search(r"\b(letter|character|symbol)\s+$", self.committed_sentence_text, re.I)
            or identifier_context
            or re.search(r"\d\s*$", self.committed_sentence_text)
        ):
            formatted_text = letters[0].upper() + punctuation + trailing_space
        else:
            formatted_text = pending_text
        LOGGER.debug("Formatted spoken-letter phrase")
        self._write_live_text(formatted_text)

    def _write_live_text(self, text: str) -> None:
        if not self.session_has_text:
            text = text.lstrip()
        if not text:
            return

        if self.sentence_start_offset is None:
            if self.needs_sentence_separator:
                self.transcript_file.write(" ")
                self.transcript_file.flush()
                self.needs_sentence_separator = False
            self.sentence_start_offset = self.transcript_file.tell()

        self.transcript_file.write(text)
        self.transcript_file.flush()
        self.session_has_text = True
        self.committed_sentence_text += text
        LOGGER.debug("Committed transcript fragment")
        log_transcription_text(TRANSCRIPTION_LOGGER, text)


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
