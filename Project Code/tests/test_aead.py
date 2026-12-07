"""Tests for AES-256-GCM update encryption (I11 step 7.4)."""
import os

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from fqids.config import load_defaults
from fqids.privacy.aead import decrypt, encrypt

KEY = bytes(range(32))
DATA = np.arange(98, dtype=np.float32).tobytes()   # a 98-parameter float32 update


def test_round_trip():
    """decrypt(encrypt(x)) == x; nonces differ between calls."""
    a, b = encrypt(KEY, DATA), encrypt(KEY, DATA)
    assert decrypt(KEY, a) == DATA and a[:12] != b[:12]


@pytest.mark.parametrize("pos", [0, 12, 50, -1])
def test_flipped_byte_raises(pos):
    """Flipping any byte (nonce, ciphertext or tag) raises InvalidTag."""
    blob = bytearray(encrypt(KEY, DATA))
    blob[pos] ^= 0x01
    with pytest.raises(InvalidTag):
        decrypt(KEY, bytes(blob))


def test_wrong_key_raises():
    """A different key fails tag verification."""
    with pytest.raises(InvalidTag):
        decrypt(os.urandom(32), encrypt(KEY, DATA))


def test_overhead():
    """Overhead = 28 bytes (12 nonce + 16 tag), equal to gates.aead_overhead."""
    assert len(encrypt(KEY, DATA)) - len(DATA) == 28 == load_defaults()["gates"]["aead_overhead"]
