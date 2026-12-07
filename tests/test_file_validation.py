from app.services.file_validation import sniff_media_type


def test_jpeg():
    assert sniff_media_type(b"\xff\xd8\xff\xe0" + b"x" * 20) == "image/jpeg"


def test_png():
    assert sniff_media_type(b"\x89PNG\r\n\x1a\n" + b"x" * 20) == "image/png"


def test_wav():
    assert sniff_media_type(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "audio/wav"


def test_unknown_format_rejected():
    assert sniff_media_type(b"MZ\x90\x00") is None


def test_empty_rejected():
    assert sniff_media_type(b"") is None


def test_riff_that_is_not_wav_rejected():
    assert sniff_media_type(b"RIFF\x00\x00\x00\x00AVI LIST") is None