"""Smoke test: the fqids package is importable."""


def test_import_fqids():
    """The installed package imports and resolves to src/fqids."""
    import fqids

    assert fqids.__file__.replace("\\", "/").endswith("src/fqids/__init__.py")
