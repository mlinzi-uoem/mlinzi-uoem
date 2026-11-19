import mlinzi


def test_version_is_set():
    assert mlinzi.__version__


def test_three_decisions():
    assert mlinzi.DECISIONS == ("Allow", "Redact", "Block")
