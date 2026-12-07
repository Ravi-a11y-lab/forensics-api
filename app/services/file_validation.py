def sniff_media_type(head: bytes) -> str | None:
    """Identify a file from its leading bytes, never from its name or Content-Type.

    Returns a media type for allowed formats, or None for anything else.
    """
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    return None