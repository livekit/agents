from collections.abc import AsyncGenerator, AsyncIterable, Iterator

from livekit.agents import APIConnectionError, tts


def take_prefix(text: str, limit: int) -> tuple[str, str]:
    """Prefer a whitespace boundary while retaining every input character."""
    if len(text) <= limit:
        return text, ""
    boundary = max((i for i in range(limit // 2, limit) if text[i].isspace()), default=-1)
    end = boundary + 1 if boundary >= 0 else limit
    return text[:end], text[end:]


def utf8_chunks(text: str, limit: int) -> Iterator[str]:
    chunks = []
    chunk = ""
    size = 0
    for char in text:
        width = len(char.encode("utf-8"))
        if width > limit:
            raise APIConnectionError(
                "Breeze append byte limit is too small for a UTF-8 character", retryable=False
            )
        if size + width > limit:
            chunks.append(chunk)
            chunk, size = "", 0
        chunk += char
        size += width
    if chunk:
        chunks.append(chunk)
    # Keep trailing whitespace with a spoken character: the API rejects blank appends.
    if len(chunks) > 1 and not chunks[-1].strip():
        previous = chunks[-2]
        boundary = len(previous.rstrip()) - 1
        if boundary > 0:
            chunks[-2] = previous[:boundary]
            chunks[-1] = previous[boundary:] + chunks[-1]
    if any(not chunk.strip() or len(chunk.encode("utf-8")) > limit for chunk in chunks):
        raise APIConnectionError(
            "Breeze append byte limit cannot accommodate this text", retryable=False
        )
    yield from chunks


async def scheduled_segments(
    input_channel: AsyncIterable[str | tts.SynthesizeStream._FlushSentinel],
    schedule: tuple[int, ...],
) -> AsyncGenerator[str | None, None]:
    chunk_index = 0
    buffer = ""
    pending_whitespace = ""
    async for data in input_channel:
        if not isinstance(data, str):
            if buffer.strip():
                yield pending_whitespace + buffer
            buffer = ""
            pending_whitespace = ""
            chunk_index = 0
            yield None
            continue
        buffer += data
        while buffer.strip():
            length = schedule[chunk_index]
            if len(buffer) < length:
                break
            text, buffer = buffer[:length], buffer[length:]
            next_index = min(chunk_index + 1, len(schedule) - 1)
            if text.strip():
                chunk_index = next_index
                yield pending_whitespace + text
                pending_whitespace = ""
            else:
                pending_whitespace += text
                # Blank windows may lower the next threshold, but must not raise it.
                if schedule[next_index] < length:
                    chunk_index = next_index
    if buffer.strip():
        yield pending_whitespace + buffer
