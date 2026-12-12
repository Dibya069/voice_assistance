import logging
import re
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from nemo_realtime_asr import (
    DEFAULT_CHUNK_SECONDS,
    SilenceEndpointDetector,
    create_audio_queue,
    silence_endpoint_chunk_count,
    streaming_chunk_feature_frames,
)
from transcript_holding import (
    LiveTranscriptWriter,
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    MAX_TRANSCRIPTION_LOG_WORDS,
    TRANSCRIPTION_LOGGER,
    TranscriptAppendingStreamHandler,
    finalize_transcript_sentence,
    format_numbers_and_currency,
    format_spoken_letter_sequences,
)


class TranscriptFormattingTests(unittest.TestCase):
    def test_formats_spoken_letter_sequences(self):
        self.assertEqual(
            format_spoken_letter_sequences("the u s government and c e o"),
            "the US government and CEO",
        )
        self.assertEqual(
            format_spoken_letter_sequences("write the letter b"),
            "write the letter B",
        )

    def test_punctuation_replaces_only_the_pending_transcript_suffix(self):
        transcript_file = StringIO("previous sentence.\nhello there")
        transcript_file.seek(0, 2)

        class FakePunctuationModel:
            def restore_punctuation(self, text):
                self.text = text
                return "Hello, there."

        model = FakePunctuationModel()
        start_offset = len("previous sentence.\n")
        formatted = finalize_transcript_sentence(
            transcript_file, start_offset, "hello there", model
        )

        self.assertEqual(formatted, "Hello, there.")
        self.assertEqual(transcript_file.getvalue(), "previous sentence.\nHello, there.")
        self.assertEqual(model.text, "hello there")

    def test_detects_sentence_end_after_sustained_silence(self):
        detector = SilenceEndpointDetector(silence_chunks=3)
        speech = np.full(1280, 0.1, dtype=np.float32)
        silence = np.zeros(1280, dtype=np.float32)

        self.assertFalse(detector.update(speech))
        self.assertFalse(detector.update(silence))
        self.assertFalse(detector.update(silence))
        self.assertTrue(detector.update(silence))
        self.assertFalse(detector.update(silence))


class AudioQueueTests(unittest.TestCase):
    def test_buffers_backlogged_audio_frames_without_dropping_or_reordering(self):
        audio_queue = create_audio_queue()
        frames = [
            (np.array([index], dtype=np.float32), index % 2 == 0)
            for index in range(64)
        ]

        for frame in frames:
            audio_queue.put_nowait(frame)

        self.assertEqual(audio_queue.qsize(), len(frames))
        for expected_audio, expected_sentence_end in frames:
            audio, is_sentence_end = audio_queue.get_nowait()
            np.testing.assert_array_equal(audio, expected_audio)
            self.assertEqual(is_sentence_end, expected_sentence_end)


class StreamingChunkTests(unittest.TestCase):
    def test_default_chunk_is_160ms_and_150ms_does_not_match_an_80ms_stride(self):
        self.assertEqual(DEFAULT_CHUNK_SECONDS, 0.16)
        self.assertEqual(streaming_chunk_feature_frames(0.16, 0.01, 8), 16)
        with self.assertRaisesRegex(ValueError, "0.08 seconds"):
            streaming_chunk_feature_frames(0.15, 0.01, 8)
        self.assertEqual(silence_endpoint_chunk_count(0.16), 4)


class NumberFormattingTests(unittest.TestCase):
    def test_debug_log_reports_formatting_without_recognized_text(self):
        transcript_file = StringIO()

        class FakePunctuationModel:
            def restore_punctuation(self, text):
                return text

        writer = LiveTranscriptWriter(transcript_file, FakePunctuationModel())

        with self.assertLogs("nemo_realtime_asr", level="DEBUG") as captured:
            with redirect_stdout(StringIO()):
                writer.append("I owe five dollars")
                writer.append(" today")

        self.assertTrue(
            any(
                "Formatted structured numeric or currency phrase" in message
                for message in captured.output
            )
        )
        self.assertFalse(any("five dollars" in message for message in captured.output))
        self.assertFalse(any("$5" in message for message in captured.output))

    def test_formats_cardinals_and_hyphenated_numbers(self):
        self.assertEqual(
            format_numbers_and_currency(
                "I have twenty-one apples and one thousand two hundred five coins."
            ),
            "I have 21 apples and 1,205 coins.",
        )

    def test_formats_ordinals_years_percentages_and_phone_numbers(self):
        self.assertEqual(
            format_numbers_and_currency(
                "The fifteenth employee completed the twenty fifth milestone."
            ),
            "The 15th employee completed the 25th milestone.",
        )
        self.assertEqual(
            format_numbers_and_currency("The fifteenth 20 fifth 30 fifth and 40 fifth."),
            "The 15th 25th 35th and 45th.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "It ran from two thousand and eighteen to twenty twenty six."
            ),
            "It ran from 2018 to 2026.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "eighteen two thousand and nineteen twenty twenty four "
                "twenty twenty five and 2026 the"
            ),
            "2018 2019 2024 2025 and 2026 the",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "The project history includes releases from 2018 and 2026."
            ),
            "The project history includes releases from 2018 and 2026.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "The department achieved ninety two point five percent availability."
            ),
            "The department achieved 92.5% availability.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "Call plus 919876543210 or plus 442079460958."
            ),
            "Call +91 98765 43210 or +44 20 7946 0958.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "and plus one eight hundred five five zero one two three while the"
            ),
            "and +1 800 550 123 while the",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "plus one eight hundred five five five zero one two three while the"
            ),
            "+1 800 555 0123 while the",
        )

    def test_formats_currency_and_cents(self):
        self.assertEqual(
            format_numbers_and_currency("I owe five dollars and twenty-five cents."),
            "I owe $5.25.",
        )
        self.assertEqual(
            format_numbers_and_currency("Eighteen seventy nine fifty dollars"),
            "$1,879.50",
        )
        self.assertEqual(
            format_numbers_and_currency("It costs two euros and fifty cents."),
            "It costs €2.50.",
        )
        self.assertEqual(
            format_numbers_and_currency("five pounds, ten rupees, and twelve yen."),
            "£5, ₹10, and ¥12.",
        )
        self.assertEqual(
            format_numbers_and_currency("That is fifty cents."),
            "That is 50¢.",
        )

    def test_formats_negative_decimal_numbers(self):
        self.assertEqual(
            format_numbers_and_currency("The value is minus three point zero five."),
            "The value is -3.05.",
        )

    def test_formats_times_with_spoken_minutes_and_am_pm(self):
        self.assertEqual(
            format_numbers_and_currency("Write now it is eight fifty six PM."),
            "Write now it is 8:56 PM.",
        )
        self.assertEqual(
            format_numbers_and_currency("At 24 teen AM"),
            "At 2:14 AM",
        )
        self.assertEqual(
            format_numbers_and_currency("3 forty AM"),
            "3:40 AM",
        )
        self.assertEqual(
            format_numbers_and_currency("It is eight oh five p m"),
            "It is 8:05 PM",
        )

    def test_formats_month_first_and_day_first_dates(self):
        self.assertEqual(
            format_numbers_and_currency(
                "Today is November sixteenth twenty twenty six."
            ),
            "Today is November 16, 2026.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "Today is November 8 eenth twenty twenty six."
            ),
            "Today is November 18, 2026.",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "It falls on the twenty-first of March twenty twenty seven."
            ),
            "It falls on March 21, 2027.",
        )
        self.assertEqual(
            format_numbers_and_currency("The date is November 16th, 2026."),
            "The date is November 16, 2026.",
        )

    def test_formats_alphanumeric_identifiers_and_large_values(self):
        self.assertEqual(
            format_numbers_and_currency("AB 223 BCC 2 c; 221 j 4442 b"),
            "AB 223 BCC 2 C; 221 J 4442 B",
        )
        self.assertEqual(
            format_numbers_and_currency("At forty 2 MG Road"),
            "At 42 MG Road",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "The budget is three trillion four hundred billion dollars."
            ),
            "The budget is $3 trillion 400 billion.",
        )

    def test_formats_grouped_number_amounts_and_preserves_large_scale_words(self):
        self.assertEqual(
            format_numbers_and_currency("Eighteen seventy nine fifty"),
            "1,879.50",
        )
        self.assertEqual(
            format_numbers_and_currency("Eighteen seventy nine"),
            "1,879",
        )
        self.assertEqual(
            format_numbers_and_currency("Two million three hundred thousand"),
            "2 million 300,000",
        )

    def test_formats_digit_by_digit_numbers_without_thousands_separators(self):
        self.assertEqual(
            format_numbers_and_currency(
                "My number is six three seven one three nine one five one zero "
                "and about twenty two thousand four hundred sixty four."
            ),
            "My number is 6371391510 and about 22,464.",
        )

    def test_keeps_leading_ten_separate_from_following_digit_sequences(self):
        self.assertEqual(
            format_numbers_and_currency("India ten five six zero zero one"),
            "India 10 56001",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "Say something like ten nine five four zero zero six seven "
                "and it is kind."
            ),
            "Say something like 10 9540067 and it is kind.",
        )
        self.assertEqual(
            format_numbers_and_currency("ten thousand"),
            "10,000",
        )

    def test_formats_digit_sequences_ending_in_ten_and_compound_suffixes(self):
        self.assertEqual(
            format_numbers_and_currency(
                "one two three four five six seven eight nine ten"
            ),
            "12345678910",
        )
        self.assertEqual(
            format_numbers_and_currency(
                "Hanover two ninety one six zero three one four"
            ),
            "Hanover 291 60314",
        )
        self.assertEqual(
            format_numbers_and_currency("three O five AM"),
            "3:05 AM",
        )

    def test_finalized_text_rewrites_only_pending_suffix_with_number_formatting(self):
        transcript_file = StringIO("previous sentence.\nI owe five dollars")
        start_offset = len("previous sentence.\n")

        class FakePunctuationModel:
            def restore_punctuation(self, text):
                return f"{text}."

        formatted = finalize_transcript_sentence(
            transcript_file, start_offset, "I owe five dollars", FakePunctuationModel()
        )

        self.assertEqual(formatted, "I owe $5.")
        self.assertEqual(transcript_file.getvalue(), "previous sentence.\nI owe $5.")

    def test_normalizes_digit_sequences_before_punctuation_restoration(self):
        transcript_file = StringIO()

        class FakePunctuationModel:
            def restore_punctuation(self, text):
                self.text = text
                return f"{text}."

        model = FakePunctuationModel()
        text = (
            "my number is six three seven one three nine one five one zero "
            "and I owe five dollars and twenty-five cents"
        )
        formatted = finalize_transcript_sentence(transcript_file, 0, text, model)

        self.assertEqual(
            model.text,
            "my number is 6371391510 and I owe 5 dollars and 25 cents",
        )
        self.assertEqual(
            formatted,
            "my number is 6371391510 and I owe $5.25.",
        )
        self.assertEqual(transcript_file.getvalue(), formatted)


class LiveTranscriptWriterTests(unittest.TestCase):
    class FakePunctuationModel:
        def restore_punctuation(self, text):
            return f"{text.strip()}."

    def test_normal_words_stream_while_number_phrase_waits_for_following_word(self):
        transcript_file = StringIO()
        terminal = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(terminal):
            writer.append("hello ")
            self.assertEqual(transcript_file.getvalue(), "hello ")
            self.assertEqual(terminal.getvalue(), "")

            writer.append("twenty two thousand")
            self.assertEqual(transcript_file.getvalue(), "hello ")
            self.assertEqual(terminal.getvalue(), "")

            writer.append(" items")
            self.assertEqual(transcript_file.getvalue(), "hello 22,000 items")
            self.assertEqual(terminal.getvalue(), "")

            writer.finalize_sentence()

        self.assertEqual(transcript_file.getvalue(), "hello 22,000 items.")
        self.assertNotIn("Final:", terminal.getvalue())

    def test_formats_year_sequence_and_spoken_phone_across_live_chunks(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append(
                "releases from eighteen two thousand and nineteen "
                "twenty twenty four twenty twenty five and 2026"
            )
            writer.append(
                " the customer service team can be reached at plus one "
                "eight hundred five five five zero one two three while the"
            )
            writer.append(" international support team")
            writer.finalize_sentence()

        self.assertEqual(
            transcript_file.getvalue(),
            "releases from 2018 2019 2024 2025 and 2026 the customer service "
            "team can be reached at +1 800 555 0123 while the international "
            "support team.",
        )

    def test_digit_by_digit_number_is_formatted_in_final_transcript_and_log(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with self.assertLogs(TRANSCRIPTION_LOGGER.name, level="INFO") as captured:
            writer.append("postal code ")
            writer.append("one six zero three one four")
            writer.append(" completed")
            writer.finalize_sentence()

        self.assertEqual(transcript_file.getvalue(), "postal code 160314 completed.")
        logged_text = re.sub(
            r"\s+",
            " ",
            " ".join(record.getMessage() for record in captured.records),
        )
        self.assertIn("postal code 160314 completed", logged_text)
        self.assertNotIn(".", logged_text)

    def test_currency_phrase_waits_and_flushes_when_normal_word_arrives(self):
        transcript_file = StringIO()
        terminal = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(terminal):
            writer.append("it costs ")
            writer.append("five dollars and twenty-five cents")
            self.assertEqual(transcript_file.getvalue(), "it costs ")
            self.assertEqual(terminal.getvalue(), "")

            writer.append(" today")
            self.assertEqual(transcript_file.getvalue(), "it costs $5.25 today")
            self.assertEqual(terminal.getvalue(), "")

    def test_scaled_currency_phrase_keeps_million_as_a_word(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("budget is two million three hundred thousand dollars")
            self.assertEqual(transcript_file.getvalue(), "budget is ")

            writer.append(" today")

        self.assertEqual(transcript_file.getvalue(), "budget is $2 million 300,000 today")

    def test_grouped_currency_amount_waits_for_the_currency_word(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("amount is eighteen seventy nine fifty")
            self.assertEqual(transcript_file.getvalue(), "amount is ")

            writer.append(" dollars today")

        self.assertEqual(transcript_file.getvalue(), "amount is $1,879.50 today")

    def test_normal_conjunction_after_number_is_not_held(self):
        transcript_file = StringIO()
        terminal = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(terminal):
            writer.append("we have five")
            self.assertEqual(transcript_file.getvalue(), "we have ")

            writer.append(" and")

        self.assertEqual(transcript_file.getvalue(), "we have 5 and")
        self.assertEqual(terminal.getvalue(), "")

    def test_time_phrase_stays_buffered_until_it_can_be_normalized(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("it is eight fifty six p m")
            self.assertEqual(transcript_file.getvalue(), "it is ")

            writer.append(" now")

        self.assertEqual(transcript_file.getvalue(), "it is 8:56 PM now")

    def test_letter_o_is_zero_in_a_live_spoken_time(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("time is three O five AM")
            writer.append(" now")

        self.assertEqual(transcript_file.getvalue(), "time is 3:05 AM now")

    def test_fragmented_time_stays_buffered_until_meridiem_arrives(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("it is 24 ")
            self.assertEqual(transcript_file.getvalue(), "it is ")

            writer.append("teen AM")
            self.assertEqual(transcript_file.getvalue(), "it is ")

            writer.append(" now")

        self.assertEqual(transcript_file.getvalue(), "it is 2:14 AM now")

    def test_subword_fragments_are_joined_before_live_time_and_date_logging(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with self.assertLogs(TRANSCRIPTION_LOGGER.name, level="INFO") as captured:
            writer.append("At the time of 2")
            writer.append("4 te")
            writer.append("en AM on nov")
            writer.append("ember 8 e")
            writer.append("enth twenty twenty six senior")
            writer.finish()

        logged_text = " ".join(captured.output)
        self.assertIn("2:14 AM", logged_text)
        self.assertIn("November 18, 2026", logged_text)
        self.assertNotIn("24 teen AM", logged_text)
        self.assertNotIn("8 eenth", logged_text)
        self.assertEqual(
            transcript_file.getvalue(),
            "At the time of 2:14 AM on November 18, 2026 senior.\n",
        )

    def test_letters_next_to_digits_are_capitalized_in_live_identifiers(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("id is 221 j 4442 b")
            writer.finish()

        self.assertEqual(transcript_file.getvalue(), "id is 221 J 4442 B.\n")

    def test_date_phrase_stays_buffered_until_the_date_is_complete(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("today is november sixteenth twenty twenty six")
            self.assertEqual(transcript_file.getvalue(), "today is ")

            writer.append(" happened")

        self.assertEqual(transcript_file.getvalue(), "today is November 16, 2026 happened")

    def test_split_ordinal_date_stays_buffered_until_year_arrives(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("today is november 8 ")
            self.assertEqual(transcript_file.getvalue(), "today is ")

            writer.append("eenth twenty twenty six")
            self.assertEqual(transcript_file.getvalue(), "today is ")

            writer.append(" with post")

        self.assertEqual(
            transcript_file.getvalue(),
            "today is November 18, 2026 with post",
        )

    def test_numeric_date_and_clock_time_are_normalized_live(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("date is november 16th, 2026 at 8:56 pm")
            writer.append(" now")

        self.assertEqual(
            transcript_file.getvalue(),
            "date is November 16, 2026 at 8:56 PM now",
        )

    def test_spoken_letter_sequences_wait_then_write_as_initialisms(self):
        transcript_file = StringIO()
        terminal = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(terminal):
            writer.append("contact u ")
            self.assertEqual(transcript_file.getvalue(), "contact ")

            writer.append("s government")
            self.assertEqual(transcript_file.getvalue(), "contact US government")
            writer.finalize_sentence()

        self.assertEqual(transcript_file.getvalue(), "contact US government.")

    def test_known_single_word_names_preserve_asr_case(self):
        transcript_file = StringIO()
        terminal = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(terminal):
            writer.append("i met aliCe at the company called megaspeEd ")

        self.assertEqual(
            transcript_file.getvalue(),
            "i met aliCe at the company called megaspeEd ",
        )
        self.assertEqual(terminal.getvalue(), "")

    def test_first_name_case_is_not_rewritten(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(
            transcript_file,
            self.FakePunctuationModel(),
        )

        with redirect_stdout(StringIO()):
            writer.append("going from here to AmanDa right")
            writer.finish()

        self.assertEqual(
            transcript_file.getvalue(),
            "going from here to AmanDa right.\n",
        )

    def test_preserves_mixed_case_words_and_joined_contraction_live(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(
            transcript_file,
            self.FakePunctuationModel(),
        )

        with redirect_stdout(StringIO()):
            writer.append("we can TaCkle AT, PriDe, mentionEd, answerSI'm getting")
            writer.finish()

        self.assertEqual(
            transcript_file.getvalue(),
            "we can TaCkle AT, PriDe, mentionEd, answerSI'm getting.\n",
        )

    def test_committed_transcription_logs_without_waiting_for_silence(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with self.assertLogs(TRANSCRIPTION_LOGGER.name, level="INFO") as captured:
            with redirect_stdout(StringIO()):
                writer.append("hello ")
                self.assertIn(
                    "hello",
                    " ".join(record.getMessage() for record in captured.records),
                )
                writer.append("twenty two thousand")
                writer.append(" items")
                writer.finalize_sentence()

        logged_text = " ".join(record.getMessage() for record in captured.records)
        self.assertIn("hello", logged_text)
        self.assertIn("22,000", logged_text)
        self.assertNotIn("twenty two thousand", logged_text)
        self.assertNotIn(".", logged_text)

    def test_silence_starts_the_next_transcription_log_on_a_new_line(self):
        stream = StringIO()
        handler = TranscriptAppendingStreamHandler(stream)
        handler.setFormatter(
            logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        )
        root_logger = logging.getLogger()
        previous_level = TRANSCRIPTION_LOGGER.level
        root_logger.addHandler(handler)
        TRANSCRIPTION_LOGGER.setLevel(logging.INFO)
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        try:
            writer.append("reliably")
            writer.finalize_sentence()
            writer.append("new words")
            writer.finalize_sentence()
        finally:
            root_logger.removeHandler(handler)
            handler.close()
            TRANSCRIPTION_LOGGER.setLevel(previous_level)

        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith("reliably"))
        self.assertTrue(lines[1].endswith("new words"))
        self.assertEqual(transcript_file.getvalue(), "reliably. new words.")

    def test_country_name_case_is_not_rewritten(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(
            transcript_file,
            self.FakePunctuationModel(),
        )

        with redirect_stdout(StringIO()):
            writer.append("across inDia singapore and gerMany ")

        self.assertEqual(
            transcript_file.getvalue(),
            "across inDia singapore and gerMany ",
        )

    def test_separates_glued_words_in_live_transcript(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(
            transcript_file,
            self.FakePunctuationModel(),
        )

        with redirect_stdout(StringIO()):
            writer.append("PMWhich upLet's UhUS somethingLike QuantIfy")

        self.assertEqual(
            transcript_file.getvalue(),
            "PMWhich upLet's UhUS somethingLike QuantIfy",
        )
    def test_single_letter_after_letter_keyword_is_capitalized(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("the letter ")
            writer.append("b")
            self.assertEqual(transcript_file.getvalue(), "the letter ")

            writer.append(" is")

        self.assertEqual(transcript_file.getvalue(), "the letter B is")

    def test_single_letter_article_is_not_mistaken_for_an_initialism(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("a dog")

        self.assertEqual(transcript_file.getvalue(), "a dog")

    def test_article_before_spoken_number_keeps_number_formatting(self):
        transcript_file = StringIO()
        writer = LiveTranscriptWriter(transcript_file, self.FakePunctuationModel())

        with redirect_stdout(StringIO()):
            writer.append("there are a ")
            writer.append("hundred people")

        self.assertEqual(transcript_file.getvalue(), "there are 100 people")


class TranscriptAppendingStreamHandlerTests(unittest.TestCase):
    def setUp(self):
        self.stream = StringIO()
        self.handler = TranscriptAppendingStreamHandler(self.stream)
        self.handler.setFormatter(
            logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        )

    def tearDown(self):
        self.handler.close()

    def emit(self, name, level, message):
        record = logging.LogRecord(
            name, level, "test.py", 1, "%s", (message,), None
        )
        self.handler.handle(record)

    def test_fragments_append_until_another_log_then_resume_with_timestamp(self):
        self.emit(TRANSCRIPTION_LOGGER.name, logging.INFO, "Hell")
        self.emit(TRANSCRIPTION_LOGGER.name, logging.INFO, "o there ")
        self.emit("nemo_realtime_asr", logging.WARNING, "queue delayed")
        self.emit(TRANSCRIPTION_LOGGER.name, logging.INFO, "again")

        lines = self.stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertRegex(
            lines[0],
            rf"^\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}} INFO\s+{re.escape(TRANSCRIPTION_LOGGER.name)}: Hello there $",
        )
        self.assertRegex(
            lines[1],
            r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} WARNING\s+nemo_realtime_asr: queue delayed$",
        )
        self.assertRegex(
            lines[2],
            rf"^\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}} INFO\s+{re.escape(TRANSCRIPTION_LOGGER.name)}: again$",
        )

    def test_transcription_wraps_after_twenty_words(self):
        self.emit(
            TRANSCRIPTION_LOGGER.name,
            logging.INFO,
            " ".join(
                f"word{index}" for index in range(MAX_TRANSCRIPTION_LOG_WORDS * 2 + 5)
            ),
        )

        lines = self.stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        for line, word_count in zip(
            lines, (MAX_TRANSCRIPTION_LOG_WORDS, MAX_TRANSCRIPTION_LOG_WORDS, 5)
        ):
            self.assertRegex(
                line,
                rf"^\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}} INFO\s+{re.escape(TRANSCRIPTION_LOGGER.name)}:",
            )
            self.assertEqual(
                len(line.split(f"{TRANSCRIPTION_LOGGER.name}: ", 1)[-1].split()),
                word_count,
            )


if __name__ == "__main__":
    unittest.main()
