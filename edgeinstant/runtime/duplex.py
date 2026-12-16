"""Transport-independent microphone and playback state machine."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import json
import logging
from threading import RLock
from time import monotonic
from typing import NamedTuple

from .backend import InvalidInput
from .detection import SPEAKING
from .conversation import AudioPiece, CameraFrame, ReplyDecoder

LOG = logging.getLogger(__name__)
TOOL_TIMEOUT_SECONDS = 15.0
TOOL_RESULT_TOKENS = 1024
IDLE_PIECES = 8  # About one minute of silence, longer than a pause between questions.


@dataclass
class _Reply:
    number: int
    decoder: ReplyDecoder
    voice: object
    before_user: object
    history_checkpoint: object
    before_frame: int
    source: tuple
    picture: object
    decode_block: int = 0
    decode_remaining: int = 0
    stop_reason: str | None = None
    tool_outputs: dict[str, str | None] | None = None
    generated: bool = False  # Text and audio of a reply with tool calls are complete; results may still be due.


class _UserTurn(NamedTuple):
    """The input a reply answers. A reply with no played audio returns it to the microphone."""

    before: object = None
    source: tuple = ()
    picture: object = None
    end_frame: int | None = None
    checkpoint: object = None


@dataclass(frozen=True)
class Backchannels:
    """Short acknowledgement clips, their rate and the acoustic thresholds that select them."""

    pcm: dict[str, bytes]
    rate: int
    threshold: float
    english_threshold: float


@dataclass(frozen=True)
class _AudioTail:
    end: int
    piece: object
    tap: object
    tip: object


@dataclass
class _AudioPrefix:
    before: object
    tip: object
    base_length: int
    base_media: int
    played_text: str | None = None
    pieces: int = 0
    first_audio: object = None
    last_audio: object = None
    tail: _AudioTail | None = None


class DuplexSession:
    """Coordinate one conversation, acoustic detector, decision and voice factory.

    A frame updates acoustic state and can queue a candidate. Generation and
    candidate work advance at tick boundaries. The player's final ACK controls
    how much assistant text is committed when a reply is interrupted.
    """

    def __init__(self, conversation, detector, decision, voice_factory, *, event_sink=None,
                 max_new_tokens=None, backchannels=None, camera=None):
        timing = detector.timing
        if not 1 <= timing.piece_frames <= timing.ring_capacity - timing.state_frames:
            raise ValueError("The microphone ring must hold a state window and an audio piece")
        self.chat = conversation
        self.detector = detector
        self.decision = decision
        self.make_voice = voice_factory
        self.timing = timing
        self.settings = detector.settings
        self.event_sink = event_sink
        self.max_new_tokens = self.settings.max_new_tokens if max_new_tokens is None else max_new_tokens
        if self.max_new_tokens < 1 or timing.voice_lead_frames < 1:
            raise ValueError("Reply limits must be positive")
        self.backchannels = backchannels
        self.reply = None
        self._updated = False
        self._speech_open = False
        self._parse_calls = None
        self.tool_timeout = TOOL_TIMEOUT_SECONDS
        self.tool_result_tokens = TOOL_RESULT_TOKENS
        self.tool_deadline = None
        self._next_turn = 0
        self._pieces = []
        self._pending = None  # The _UserTurn waiting for begin_response()
        self._idle_history = None
        self._next_user_usage = (0, 0)
        self._prefix = None
        self._picture = None
        self.camera = camera
        self._window = self._margin = (0, 0)
        if camera is not None:
            tokens, visual = self.chat.processor.camera_reserve(camera)
            row = self.chat.backend.embedding_bytes
            # Cached media vectors plus prepared embeddings and three int64 position axes.
            self._window = tokens, tokens * (2 * row + 3 * 8)
            self._margin = visual, visual * row
        self._camera_frames = deque(maxlen=camera.pairs if camera else 0)
        self._pending_camera = deque(maxlen=camera.max_frames if camera else 0)
        self._first_camera = None
        self._next_camera_capture = None
        self._candidate = None
        self._encoded_through = self._committed_through = 0
        self._last_speech = None  # The latest microphone frame that held speech.
        # Silence kept from an idle microphone covers the camera window, whose frames align with this audio.
        self._idle_samples = camera.max_frames * timing.sample_rate // camera.fps if camera else 1
        self._onset = self._last_decision = self._last_yield = self._last_backchannel = None
        self._events = []
        self._lock = RLock()
        self.failed = False

    @property
    def ring(self):
        return self.detector.ring

    def realtime_work(self):
        """Reserve the shared model while the transport has runnable work."""
        return self.chat.backend.executor.realtime()

    def _observe(self, kind, **data):
        if self.event_sink is not None:
            self.event_sink(dict(type=kind, **data))

    def _event(self, kind, **data):
        self._observe(kind, **data)
        self._events.append(dict(type=kind, **data))

    def _dispatch(self, operation, callback, *args):
        with self._lock, self.realtime_work():
            if self.failed:
                raise RuntimeError("The session has failed")
            try:
                if self.tool_deadline is not None and monotonic() >= self.tool_deadline:
                    self._expire_tool_calls()
                callback(*args)
            except InvalidInput as error:
                self._event("error", operation=operation, code="invalid_input", message=str(error))
            except Exception as error:
                LOG.exception("Duplex operation %s failed", operation)
                reply = self.reply
                self._event("error", operation=operation, error_type=type(error).__name__, message=str(error),
                            frame=self.ring.end, turn=reply.number if reply else None)
                recoverable = operation == "tick" and reply is not None
                if reply is not None:
                    try:
                        if recoverable:
                            self._request_stop("error")
                        else:
                            self._cancel("error")
                    except Exception as rollback_error:
                        LOG.exception("Duplex reply rollback failed")
                        recoverable = False
                        self._event("error", operation="rollback", message=str(rollback_error))
                self.failed = not recoverable
            events, self._events = self._events, []
            return events

    def update(self, *, instructions=None, tools=(), parse_calls=None, tool_timeout_seconds=TOOL_TIMEOUT_SECONDS,
               max_tool_result_tokens=TOOL_RESULT_TOKENS):
        """Set the system instructions, tools and tool-result policy once, before any input."""
        return self._dispatch("update", self._update, instructions, tools, parse_calls, tool_timeout_seconds,
                              max_tool_result_tokens)

    def _update(self, instructions, tools, parse_calls, timeout, result_tokens):
        """Apply the whole tool configuration; instructions=None keeps the current system prompt."""
        if self.ring.end or self._next_turn:
            raise InvalidInput("Update the session before sending input")
        if not timeout > 0 or not result_tokens > 0:
            raise InvalidInput("tool_timeout_seconds and max_tool_result_tokens must be positive")
        previous = self._parse_calls, self.tool_result_tokens
        self._parse_calls, self.tool_result_tokens = None, result_tokens
        try:
            if instructions is not None or tools or self._updated:
                reserve = self._idle_reserve()[0]
                self.chat.configure(instructions=instructions, tools=tools or None,
                                    reserve=reserve + (self._tool_round_trip() if tools else 0))
        except Exception:
            self._parse_calls, self.tool_result_tokens = previous
            raise
        self._parse_calls = parse_calls if tools else None
        self.tool_timeout = timeout
        self._updated = True
        self._event("session.updated", session=dict(instructions=self.chat.instructions, tools=list(tools),
                                                    tool_timeout_seconds=timeout,
                                                    max_tool_result_tokens=result_tokens))

    def tool_output(self, call_id, output):
        return self._dispatch("tool_output", self._tool_output, call_id, output)

    def _tool_output(self, call_id, output):
        reply = self.reply
        if (self.tool_deadline is None or call_id not in reply.tool_outputs
                or reply.tool_outputs[call_id] is not None):
            self._event("response.function_call_output.discarded", call_id=call_id)
            return
        reply.tool_outputs[call_id] = output
        self._event("conversation.item.created", turn=reply.number,
                    item=dict(type="function_call_output", call_id=call_id))
        if None not in reply.tool_outputs.values():
            self.tool_deadline = None
            self._settle()

    def _expire_tool_calls(self):
        """Answer each call that missed the deadline with an error result, then continue like any result."""
        reply = self.reply
        for call_id, output in reply.tool_outputs.items():
            if output is None:
                reply.tool_outputs[call_id] = json.dumps({"error": f"No result within {self.tool_timeout:g} s"})
                self._event("response.function_call_output.timeout", turn=reply.number, call_id=call_id)
        self.tool_deadline = None
        self._settle()

    def feed(self, frame, *, playing=None):
        """Take one microphone frame and schedule any pending inference."""
        return self._dispatch("feed", self._feed, frame, playing)

    def _feed(self, frame, playing):
        observation = self.detector.feed(frame, playing)
        self._observe("microphone", pcm=frame, frame=observation.frame)
        end, reading = observation.frame + 1, observation.current
        if reading.speaking:
            self._last_speech = observation.frame
            if self._onset is None:
                self._onset = max(self._committed_through, end - self.settings.onset_frames)
            self._last_decision = None
            if self.reply is None:
                self._candidate = None
        if end - self._encoded_through >= self.timing.ring_capacity - self.timing.state_frames:
            boundary = self._encoded_through + self.timing.piece_frames
            self._seal(self._encode_to(boundary), boundary)
        self._observe("state", frame=observation.frame, audible=observation.audible,
                      probabilities=reading.probabilities, backchannel=reading.backchannel, english=reading.english)
        if len(observation.recent) >= 2:
            pair = reading.speaking, observation.recent[1].speaking
            if pair == (True, True) and not self._speech_open or pair == (False, False) and self._speech_open:
                self._speech_open = not self._speech_open
                self._event("speech_started" if self._speech_open else "speech_stopped", frame=observation.frame - 1)
            self._consider(observation)
        self._consider_backchannel(observation)

    def _consider(self, observation):
        reply = self.reply
        if reply is None:
            if self._onset is not None and self._due(observation, self._last_decision, playing=False):
                self._candidate = (observation, None)
        elif reply.stop_reason is not None:
            return
        elif reply.tool_outputs is not None and not observation.audible:
            # While tools run and nothing plays, a pause in the user's speech is judged as speech during playback.
            if self._onset is not None and self._due(observation, self._last_decision, playing=False):
                self._candidate = (observation, ("waiting", reply.number))
        elif not reply.voice.played and observation.current.speaking and observation.recent[1].speaking:
            self._request_stop("speech_before_playback")
        elif observation.audible and self._due(observation, self._last_yield, playing=True):
            self._candidate = (observation, reply.number)

    def _due(self, observation, last, *, playing):
        """The decision interval has passed and the acoustic trigger holds for this mode."""
        interval = self.settings.playback_interval if playing else self.settings.decision_interval
        trigger = self.decision.playback_trigger if playing else self.decision.trigger
        return (last is None or observation.frame + 1 - last >= interval) and observation.held(playing=playing) >= trigger

    def _consider_backchannel(self, observation):
        end, reading, clips = observation.frame + 1, observation.current, self.backchannels
        timing = self.timing
        if (clips and self.reply is None and not observation.audible
                and self._onset is not None and end - self._onset >= timing.backchannel_onset_frames
                and (self._last_backchannel is None or end - self._last_backchannel >= timing.backchannel_interval)
                and reading.state == SPEAKING and reading.backchannel >= clips.threshold):
            self._last_backchannel = end
            user_language = "english" if reading.english >= clips.english_threshold else "chinese"
            self._event("backchannel", pcm=clips.pcm[user_language], rate=clips.rate, frame=observation.frame)

    def _encode_to(self, end):
        wave = self.ring.read(self._encoded_through, end)
        return self.chat.encode_audio(wave, self.timing.sample_rate)

    def _seal(self, piece, end):
        self._pieces.append(piece)
        self._encoded_through = end
        self.ring.release_before(min(end, max(0, self.ring.end - self.timing.state_frames)))
        self._check_audio_budget()

    def _trim_microphone(self):
        """Bound the audio an open microphone collects between replies.

        Silence beyond IDLE_PIECES is dropped except for its latest part. Speech that got no answer stays available
        to the next question until it takes half the conversation budget. Then its older half is dropped.
        """
        pieces = self._pieces
        samples = self.timing.frame_samples
        start = self._encoded_through - sum(piece.samples for piece in pieces) // samples
        if (2 * sum(piece.count for piece in pieces) > self.chat.token_budget
                or 2 * sum(piece.media_bytes for piece in pieces) > self.chat.media_budget_bytes):
            keep = (len(pieces) + 1) // 2
        elif len(pieces) > IDLE_PIECES and (self._last_speech is None or self._last_speech < start):
            keep, span = 0, 0
            while span < self._idle_samples and keep < len(pieces):
                keep += 1
                span += pieces[-keep].samples
        else:
            return
        if self._prefix is not None:
            self.chat.restore(self._prefix.before)
            self._prefix = None
        del pieces[:-keep]
        start = self._encoded_through - sum(piece.samples for piece in pieces) // samples
        self._committed_through = max(self._committed_through, start)
        if self._onset is not None:
            self._onset = max(self._onset, start)

    def _audio_budget(self, tail=None, suffix=None):
        pieces = self._pieces if tail is None else (*self._pieces, tail)
        tokens = sum(piece.count for piece in pieces)
        media = sum(piece.media_bytes for piece in pieces)
        if suffix is None:
            overhead = self.chat.audio_suffix(self._picture)["input_ids"].shape[-1]
            if self._picture is not None:
                media += self._picture.vectors.nbytes + self._picture.grid.nbytes
        else:
            overhead = suffix.length
            media += suffix.media_bytes
        return self._with_reply(tokens + overhead + len(self.chat.processor.state_prefix_ids)), media

    # Token budget: every reservation below is built from these definitions.
    def _reply_room(self):
        """The longest reply and its end marker."""
        return self.max_new_tokens + self.chat.reply_closer_tokens

    def _tool_round_trip(self):
        """Tool results up to their token cap, then a second reply."""
        return self.tool_result_tokens + self._reply_room()

    def _with_reply(self, tokens):
        """Tokens plus one reply, and one tool round trip once tools are declared."""
        room = tokens + self._reply_room()
        return room if self._parse_calls is None else room + self._tool_round_trip()

    def _idle_reserve(self, tokens=0, media=0):
        """Room for the next user turn: at least one microphone piece or the camera window, then its reply."""
        return self._with_reply(max(tokens, self.chat.microphone_reserve, self._window[0])), max(media, self._window[1])

    def _check_audio_budget(self, tail=None):
        tokens, media = self._audio_budget(tail)
        if tokens > self.chat.token_budget:
            raise BufferError(f"Pending microphone range [{self._committed_through}, {self.ring.end}) exceeds token budget")
        if media > self.chat.media_budget_bytes:
            raise BufferError(f"Pending microphone range [{self._committed_through}, {self.ring.end}) exceeds media budget")

    def _fits(self, reserve, reserve_media, prefix=None):
        length = self.chat.backend.length if prefix is None else prefix.base_length
        media = self.chat.media_bytes if prefix is None else prefix.base_media
        return length + reserve <= self.chat.token_budget and media + reserve_media <= self.chat.media_budget_bytes

    def _audio_prefix(self, playing, tail=None, *, end=None, suffix=None, lookahead=None):
        prefix = self._prefix
        played_text = self.reply.voice.heard_text if playing else None
        if playing and prefix is not None and prefix.played_text != played_text:
            prefix = None
        if playing and prefix is None:
            self.chat.interrupt(played_text=played_text)
        if not playing:
            reserve, reserve_media = self._audio_budget(tail if tail is not None else lookahead, suffix)
            if not self._fits(reserve, reserve_media, prefix):
                if prefix is not None:
                    self.chat.restore(prefix.before)
                self._prefix = prefix = None
                self._compact(reserve=reserve, reserve_media=reserve_media, keep_latest=lookahead is not None)
        if prefix is None:
            base = self.chat.snapshot()
            prefix = self._prefix = _AudioPrefix(base, base, self.chat.backend.length, self.chat.media_bytes,
                                                played_text=played_text)
        elif prefix.tail is not None:
            if tail is not None and prefix.tail.end == end and prefix.pieces == len(self._pieces):
                if playing:
                    self.chat.restore(prefix.tail.tip)
                return prefix
            self.chat.restore(prefix.tip)
            prefix.tail = None
        elif playing:
            self.chat.restore(prefix.tip)
        if prefix.pieces == len(self._pieces):
            return prefix
        try:
            while prefix.pieces < len(self._pieces):
                block = self._unread_block(prefix.pieces)
                self._append_piece(prefix, block[0] if len(block) == 1 else AudioPiece.join(block), committed=True)
                prefix.pieces += len(block) - 1
            prefix.tip = self.chat.snapshot()
        except Exception:
            self.chat.restore(prefix.tip)
            self._prefix = None
            raise
        return prefix

    def _unread_block(self, first):
        """The next pieces to prefill: one at a time, or a larger block while many wait, as after a trim.

        The decision head reads its taps from the first and last piece, so those two always stand alone.
        """
        if not first or len(self._pieces) - first <= IDLE_PIECES:
            return self._pieces[first:first + 1]
        stop, tokens = first + 1, self._pieces[first].count
        while stop < len(self._pieces) - 1 and tokens + self._pieces[stop].count <= self.timing.history_block_tokens:
            tokens += self._pieces[stop].count
            stop += 1
        return self._pieces[first:stop]

    def _append_piece(self, prefix, piece, *, committed):
        first = prefix.pieces == 0
        tap = self.chat.append_audio(piece, first=first, layers=self.decision.layers)
        if committed:
            prefix.pieces += 1
            if first:
                prefix.first_audio = tap
            prefix.last_audio = tap
        return tap

    def _prepare_candidate(self, end, *, playing):
        if end < self._encoded_through:
            # A busy transport may have sealed newer audio while the decision waited.
            return None
        last_tail = self._prefix.tail if self._prefix is not None else None
        tail = None
        if end > self._encoded_through:
            tail = last_tail.piece if last_tail is not None and last_tail.end == end else self._encode_to(end)
            self._check_audio_budget(tail)
        prefix = self._audio_prefix(playing, tail, end=end)
        if tail is not None and prefix.tail is None:
            tap = self._append_piece(prefix, tail, committed=False)
            prefix.tail = _AudioTail(end, tail, tap, self.chat.snapshot())
        last_audio = prefix.tail.tap if prefix.tail is not None else prefix.last_audio
        if last_audio is None:
            return None
        candidate = self.chat.candidate(prefix.first_audio or last_audio, last_audio,
                                        layers=self.decision.layers, suffix=self.chat.prepare_suffix(self._picture))
        return prefix, candidate

    def _restore_audio_tip(self):
        if self._prefix is not None:
            self.chat.restore(self._prefix.tail.tip if self._prefix.tail is not None else self._prefix.tip)

    def _camera_window(self, end, audio):
        rate = self.timing.sample_rate
        stop = end * self.timing.frame_samples
        span = sum(piece.samples for piece in audio)
        window = self.camera.max_frames * rate // self.camera.fps if self.camera else 0
        origin = stop - (span or window)
        start = max(origin, stop - window)
        # Typed turns without audio include captures at the current microphone cursor.
        frames = [frame for frame in self._camera_frames
                  if frame.start >= start and (frame.sample < stop if span else frame.sample <= stop)]
        return frames, (frames[0].start if frames and not span else origin) / rate

    def _replace_with_camera(self, end, before, **content):
        """Rebuild this microphone turn as one camera block when captured frames cover it."""
        frames, origin = self._camera_window(end, self._pieces)
        if not frames:
            return None
        audio_only = self.chat.snapshot()
        self.chat.restore(before)
        checkpoint = self._append_camera_user(frames, origin, **content)
        if checkpoint is None:
            self.chat.restore(audio_only)
        return checkpoint

    def _append_camera_user(self, frames, origin, *, audio=(), text=None, image=None,
                            remember=False):
        block = self.chat.prepare_cached_camera(frames, origin=origin, audio=audio, text=text, image=image)
        patches = len(block.camera.times)
        while block.camera.times:
            reserve = self._with_reply(block.length)
            if not self._fits(reserve, block.media_bytes):
                try:
                    self._compact(reserve=reserve, reserve_media=block.media_bytes)
                except BufferError:
                    pass
            if self._fits(reserve, block.media_bytes):
                if len(block.camera.times) < patches:
                    self._event("media_budget", media="camera", action="thinned")
                before = self.chat.snapshot()
                self.chat.append_user(block, remember=remember)
                self._observe("camera_user", frames=frames, origin=origin, block=block)
                return before
            block = self.chat.reduce_camera(block)
        self._event("media_budget", media="camera", action="omitted")
        return None

    def _test_action(self, observation, *, playing):
        end = observation.frame + 1
        live = self.chat.snapshot() if playing else None
        accepted = False
        try:
            prepared = self._prepare_candidate(end, playing=playing)
            if prepared is None:
                return
            prefix, candidate = prepared
            action = self.decision.evaluate(candidate, observation, playing=playing)
            self._observe("candidate", history=self.chat.history, step=candidate.suffix)
            self._event("decision", frame=observation.frame, playback=playing,
                        action=action.name, probabilities=action.probabilities)
            if action.name == "answer":
                if prefix.tail is not None:
                    self._seal(prefix.tail.piece, end)
                checkpoint = self._replace_with_camera(end, prefix.before, audio=self._pieces, image=self._picture)
                self._start(_UserTurn(checkpoint or prefix.before, tuple(self._pieces), self._picture, end, checkpoint))
                self._pieces.clear()
                self._prefix = self._picture = None
                self._encoded_through = end
                accepted = True
            elif action.name == "ignore":
                if prefix.tail is not None:
                    tail = prefix.tail
                    self._seal(tail.piece, end)
                    prefix.pieces += 1
                    prefix.first_audio, prefix.last_audio = candidate.first_audio, candidate.last_audio
                    prefix.tip, prefix.tail = tail.tip, None
                self._committed_through = end
                self._onset = self._last_decision = None
                if not playing:
                    self._trim_microphone()
        finally:
            if not accepted:
                if live is not None:
                    self.chat.restore(live)
                else:
                    self._restore_audio_tip()
        if action.name == "yield":
            self._request_stop("yield")

    def _service_mic(self):
        pending = self._candidate
        end = self.ring.end if pending is None else pending[0].frame + 1
        boundary = self._encoded_through + self.timing.piece_frames
        if boundary <= end:
            piece = self._encode_to(boundary)
            self._seal(piece, boundary)
            if self.reply is None:
                self._trim_microphone()
                self._audio_prefix(playing=False, lookahead=piece)
            return
        self._candidate = None
        if pending is None:
            return
        observation, turn = pending
        if turn is None and self.reply is None:
            self._last_decision = end
            self._test_action(observation, playing=False)
        elif isinstance(turn, tuple):
            reply = self.reply
            if (reply is not None and turn[1] == reply.number and reply.stop_reason is None
                    and reply.tool_outputs is not None):
                self._last_decision = end
                self._test_waiting(observation)
        elif self.reply is not None and turn == self.reply.number and self.reply.stop_reason is None:
            self._last_yield = end
            self._test_action(observation, playing=True)

    def _test_waiting(self, observation):
        """A pending reply holds the floor. Only a yield decision cancels the tool wait."""
        live = self.chat.snapshot()
        try:
            prepared = self._prepare_candidate(observation.frame + 1, playing=True)
            if prepared is None:
                return
            action = self.decision.evaluate(prepared[1], observation, playing=True)
            self._observe("candidate", history=self.chat.history, step=prepared[1].suffix)
            self._event("decision", frame=observation.frame, playback=True, waiting=True,
                        action=action.name, probabilities=action.probabilities)
        finally:
            self.chat.restore(live)
        if action.name == "yield":
            self._request_stop("speech_before_playback")
            self._last_decision = None  # Let the at-rest path take the same speech up on the next frame.
        else:
            self._onset = None  # This speech is settled; wait for new speech.

    def stage_image(self, image):
        return self._dispatch("image", self._stage_image, image)

    def _stage_image(self, image):
        picture = self.chat.encode_image(image)
        self._picture = picture
        self._event("image.accepted")

    def stop_camera(self):
        return self._dispatch("camera_stop", self._stop_camera)

    def _stop_camera(self):
        self._camera_frames.clear()
        self._pending_camera.clear()
        self._first_camera = self._next_camera_capture = None

    def stage_camera_frame(self, image, *, captured=None):
        return self._dispatch("camera", self._stage_camera_frame, image, monotonic() if captured is None else captured)

    def _stage_camera_frame(self, image, captured):
        if self.camera is None:
            raise InvalidInput("The package has no camera configuration")
        interval = 1 / self.camera.fps
        # The browser timer can arrive early by a tenth of a frame (50 ms at 2 fps).
        # Advance the sampling deadline from its slot so this tolerance does not accumulate.
        tolerance = interval / 10
        due = captured if self._next_camera_capture is None else self._next_camera_capture
        if captured + tolerance < due:
            return
        frame = CameraFrame(self.ring.end * self.timing.frame_samples, image)
        if self.reply is not None:
            self._pending_camera.clear()  # During playback, only the latest capture waits.
        self._pending_camera.append(frame)
        if self.reply is None and self._idle_history is None:
            self._drain_camera()
        else:
            self._observe("camera_queued", sample=frame.sample, captured=captured)
        self._next_camera_capture = max(due, captured - tolerance) + interval

    def _drain_camera(self):
        while self._pending_camera:
            self._encode_pending_camera()

    def _encode_pending_camera(self):
        frame = self._pending_camera.popleft()
        first, self._first_camera = self._first_camera, None
        if first is None and self.camera.max_frames > 1:
            self._first_camera = frame
            return
        encoded = self.chat.encode_camera_pair(first or frame, frame, self.camera)
        self._camera_frames.append(encoded)
        self._observe("camera_frame", sample=frame.sample, frame=encoded)

    def _start(self, turn=_UserTurn()):
        if self.reply is not None:
            raise InvalidInput("A reply is already active")
        number = self._next_turn + 1
        voice = self.make_voice(self.chat, seed=self.settings.seed + number, timing=self.timing)
        self._next_user_usage = self.chat.current_user_usage()
        output = self.chat.start_reply()
        self._next_turn = number
        decoder = ReplyDecoder(self.chat, output, self.max_new_tokens, voice=voice)
        self.reply = _Reply(number, decoder, voice, turn.before, turn.checkpoint,
                            self._committed_through, turn.source, turn.picture)
        self._observe("reply_started", turn=number, start_frame=self._onset,
                      end_frame=self.ring.end if turn.end_frame is None else turn.end_frame,
                      history=self.chat.history, step=output)
        self._onset = self._last_decision = self._last_yield = self._candidate = None
        if turn.end_frame is not None:
            self._committed_through = turn.end_frame
        self._event("start", turn=number)

    def user(self, text=None, *, audio=None, image=None, sampling_rate=None,
             respond=False):
        return self._dispatch("user", self._user, text, audio, image, sampling_rate, respond)

    def _user(self, text, audio, image, rate, respond):
        if self.reply is not None:
            self._event("error", code="turn_busy", message="Finish or stop the current reply before sending input")
            return
        if self.chat.waiting_for_reply:
            raise InvalidInput("Start the pending reply before sending more input")
        pending_mic = bool(self._pieces) or self.ring.end > self._encoded_through
        staged = self._picture if pending_mic or respond else None
        if text is None and audio is None and image is None and staged is None and not (respond and pending_mic):
            raise InvalidInput("Provide text, audio or image")
        if text is not None and not isinstance(text, str):
            raise InvalidInput("Expected user text as a string")
        self._finish_idle_history()
        self._drain_camera()
        end = self.ring.end
        camera_before = None
        if pending_mic:
            picture = staged if image is None else self.chat.encode_image(image)
            extra = None if audio is None else self.chat.encode_audio(*self.chat.user_audio(audio, rate))
            suffix = self.chat.prepare_suffix(picture, text=text)
            prefix = self._flush_mic(suffix=suffix, extra=extra)
            pieces = self._pieces if extra is None else (*self._pieces, extra)
            camera_before = self._replace_with_camera(end, prefix.before, audio=pieces, text=text, image=picture)
            if camera_before is None:
                self.chat.append_user(suffix, remember=False)
            self._pending = _UserTurn(camera_before or prefix.before, tuple(self._pieces), staged, end, camera_before)
            self._pieces.clear()
            self._prefix = self._picture = self._candidate = None
        else:
            if staged is not None and image is None:
                image = staged.picture
            frames, origin = self._camera_window(end, ())
            media = None
            if frames:
                picture = staged if staged is not None and image is staged.picture else (
                    None if image is None else self.chat.encode_image(image)
                )
                pieces = () if audio is None else (self.chat.encode_audio(*self.chat.user_audio(audio, rate)),)
                camera_before = self._append_camera_user(
                    frames, origin, audio=pieces, text=text, image=picture, remember=True,
                )
                if camera_before is not None:
                    self._picture = self._candidate = None
                else:
                    media = {"audio": pieces[0].vectors} if pieces else {}
                    if picture is not None:
                        media["image"] = picture.vectors
            if camera_before is None:
                block = self.chat.prepare_user(text, audio=audio, image=image, sampling_rate=rate, media=media)
                self._compact(reserve=self._with_reply(block.length), reserve_media=block.media_bytes)
                self.chat.append_user(block)
            self._pending = _UserTurn(checkpoint=camera_before)
        if respond:
            self._picture = None
            self._begin_response()

    def _flush_mic(self, *, suffix=None, extra=None):
        while self.ring.end > self._encoded_through:
            end = min(self.ring.end, self._encoded_through + self.timing.piece_frames)
            self._seal(self._encode_to(end), end)
        if not self._pieces:
            return None
        prefix = self._audio_prefix(playing=False, tail=extra, suffix=suffix)
        if extra is not None:
            self._append_piece(prefix, extra, committed=False)
        return prefix

    def begin_response(self):
        return self._dispatch("respond", self._begin_response)

    def _begin_response(self):
        if not self.chat.waiting_for_reply:
            raise InvalidInput("No user input is waiting for a reply")
        pending, self._pending = self._pending or _UserTurn(), None
        self._start(pending)

    def respond(self, stream=True):
        """Stream a half-duplex reply, or collect it with immediate PCM ACKs."""
        events = self._respond(auto_ack=not stream)
        return events if stream else list(events)

    def _respond(self, auto_ack):
        yield from self.begin_response()
        while self.reply is not None and not self.failed:
            if not self.ready():
                yield dict(type="playback_pending", turn=self.reply.number, sample_end=self.reply.voice.emitted)
                return
            for event in self.tick():
                yield event
                if auto_ack and event["type"] == "audio":
                    yield from self.acknowledge(event["turn"], event["sample_end"])
        while not self.failed and self._idle_history is not None:
            yield from self.tick()

    def _voice_ready(self):
        reply = self.reply
        return (reply is not None and reply.stop_reason is None and not reply.voice.done
                and reply.voice.emitted - reply.voice.played < self.timing.voice_lead_frames * reply.voice.samples_per_frame)

    def _mic_ready(self):
        return self._candidate is not None or self.ring.end - self._encoded_through >= self.timing.piece_frames

    def ready(self):
        return not self.failed and (
            self._idle_history is not None or self._voice_ready() or self._mic_ready() or bool(self._pending_camera)
        )

    def tick(self):
        """Keep playback fed and service conversational decisions between audio stages."""
        return self._dispatch("tick", self._tick)

    def _tick(self):
        if self._idle_history is not None:
            self._compact_idle_history()
            return
        if self.reply is None and self._pending_camera:
            self._encode_pending_camera()
            return
        if not self._voice_ready():
            if self._mic_ready():
                self._service_mic()
            elif self._pending_camera:
                # A full playback lead, or a completed reply, leaves room for one camera quantum.
                self._encode_pending_camera()
            return
        reply = self.reply
        voice = reply.voice
        low_lead = 1000 * (voice.emitted - voice.played) < voice.sample_rate * self.timing.playback_decision_lead_ms
        if self._candidate is not None and not low_lead:
            # A decision may stop playback. Use the existing audio lead instead
            # of waiting for generation to reach the full backpressure limit.
            self._service_mic()
            return
        urgent = voice.emitted > 0 and low_lead
        with self.chat.backend.executor.urgent_playback() if urgent else nullcontext():
            settle = self._advance_reply(reply)
        if settle:
            self._settle()

    def _advance_reply(self, reply):
        voice = reply.voice
        if not reply.decode_remaining:
            progressed, frame = voice.advance_stage()
            if frame is not None:
                self._event("audio", turn=reply.number, **frame)
            if progressed or voice.done:
                return True
            blocks = self.timing.decode_blocks
            reply.decode_remaining = blocks[reply.decode_block]
            reply.decode_block = min(reply.decode_block + 1, len(blocks) - 1)
        self._decode_reply_token(reply)
        return False

    def _decode_reply_token(self, reply):
        reply.decode_remaining -= 1
        decoder = reply.decoder
        token = decoder.next()
        if token is not None:
            self._event("text", turn=reply.number, token=token, text=decoder.text)
        if decoder.done:
            reply.decode_remaining = 0
            if decoder.tool_ids and self._parse_calls is not None:
                calls = self._parse_calls(decoder.tool_markup)
                if calls:
                    reply.tool_outputs = dict.fromkeys(call["id"] for call in calls)
                    self.tool_deadline = monotonic() + self.tool_timeout
                    for call in calls:
                        self._event("response.function_call_arguments.done", turn=reply.number,
                                    call_id=call["id"], **call["function"])

    def acknowledge(self, turn, sample_end):
        return self._dispatch("playback_ack", self._acknowledge, turn, sample_end)

    def _acknowledge(self, turn, end):
        reply = self.reply
        if reply is None or turn != reply.number:
            return
        if not isinstance(end, int) or not reply.voice.played <= end <= reply.voice.emitted:
            raise InvalidInput("Playback ACK outside the emitted range")
        if reply.voice.acknowledge(end):
            self.detector.acknowledge()
            reply.before_user = reply.picture = None
            reply.source = ()
        self._observe("playback_ack", turn=turn, sample_end=end)
        self._settle()

    def _settle(self):
        reply = self.reply
        if reply.tool_outputs is not None and reply.voice.done and not reply.generated and reply.stop_reason is None:
            reply.generated = True
            self._event("tool_calls_generated", turn=reply.number)
        if (reply.stop_reason is not None or self.tool_deadline is not None
                or not reply.voice.done or reply.voice.played != reply.voice.emitted):
            return
        if reply.tool_outputs is None:
            self.chat.finish_reply()
        else:
            try:
                self.chat.append_tool_results(reply.tool_outputs.values(), limit=self.tool_result_tokens,
                                              reserve=self._reply_room())
            except InvalidInput:
                self._request_stop("tool_result_too_large")
                raise
        self.reply = self._prefix = self._candidate = None
        self._event("end", turn=reply.number, played_samples=reply.voice.played, text=reply.voice.text)
        if reply.tool_outputs is None:
            self._after_reply(reply.history_checkpoint)
        else:
            self._start(_UserTurn(checkpoint=reply.history_checkpoint))

    def _after_reply(self, checkpoint):
        reserve, media = self._idle_reserve(*self._next_user_usage)
        if checkpoint is not None or not self._fits(reserve, media):
            self._idle_history = self._compact_steps(
                checkpoint=checkpoint, reserve=reserve, reserve_media=media, keep_latest=True,
            )

    def _compact_idle_history(self):
        try:
            next(self._idle_history)
        except StopIteration:
            self._idle_history = None

    def _finish_idle_history(self):
        while self._idle_history is not None:
            self._compact_idle_history()

    def _compact(self, **limits):
        for _ in self._compact_steps(**limits):
            pass

    def _compact_steps(self, *, checkpoint=None, **limits):
        if checkpoint is not None:
            limits["camera_turn"] = (checkpoint, self.camera.fps)
        dropped = yield from self.chat.compact_history_steps(margin=self._margin, **limits)
        if dropped:
            self._event("history_compacted", dropped_turns=dropped, tokens=self.chat.backend.length)

    def interrupt(self):
        return self._dispatch("interrupt", self._request_stop, "requested")

    def _request_stop(self, reason):
        reply = self.reply
        if reply is None or reply.stop_reason is not None:
            return
        reply.stop_reason = reason
        self.tool_deadline = None
        self._candidate = None
        if reply.voice.played == reply.voice.emitted:
            self._cancel(reason)
            return
        self._event("stop_requested", turn=reply.number, played_samples=reply.voice.played,
                    emitted_samples=reply.voice.emitted, reason=reason)

    def confirm_stop(self, turn, sample_end):
        return self._dispatch("confirm_stop", self._confirm_stop, turn, sample_end)

    def _confirm_stop(self, turn, end):
        reply = self.reply
        if reply is None or turn != reply.number:
            return
        if reply.stop_reason is None:
            raise InvalidInput("No stop requested for this reply")
        self._acknowledge(turn, end)
        self._cancel(reply.stop_reason)

    def _cancel(self, reason):
        reply = self.reply
        if reply is None:
            return
        self.tool_deadline = None
        heard = reply.voice.heard_text
        # Never replay a request that has already been dispatched to a client.
        withdrew = not heard and reply.tool_outputs is None and self.chat.withdraw_user()
        if not withdrew:
            if reply.voice.played == 0 and reply.tool_outputs is None and reply.before_user is not None:
                self.chat.restore(reply.before_user)
                self._pieces[:0] = reply.source
                self._committed_through = self._onset = reply.before_frame
                if self._picture is None:
                    self._picture = reply.picture
                withdrew = True
            else:
                self.chat.interrupt(played_text=heard)
        self.reply = self._prefix = self._candidate = None
        self._event("stop", turn=reply.number, text=heard, played_samples=reply.voice.played, reason=reason)
        if not withdrew:
            self._after_reply(reply.history_checkpoint)

    def close(self):
        return self._dispatch("close", self._close)

    def _close(self):
        self._cancel("close")
        self._finish_idle_history()
        if not self.chat.waiting_for_reply:
            self._flush_mic()
