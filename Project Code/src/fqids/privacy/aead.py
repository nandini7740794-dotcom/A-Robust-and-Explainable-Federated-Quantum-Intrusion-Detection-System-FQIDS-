"""AES-256-GCM protection of serialized client updates (I11 step 7.4, S4 §10).

``encrypt`` returns a 12-byte random nonce (``os.urandom``) followed by the AES-GCM
ciphertext and 16-byte tag, so the overhead is 28 bytes. ``decrypt`` verifies the tag
and raises ``cryptography.exceptions.InvalidTag`` on tampering. Classical-channel
authentication is assumed (stated in the paper).
"""
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NONCE_BYTES = 12  # 96-bit nonce (S4 §10)


def encrypt(key, data):
    """nonce ‖ AESGCM(key).encrypt(nonce, data); ``key`` must be 32 bytes (AES-256)."""
    if len(key) != 32:
        raise ValueError("AES-256 needs a 32-byte key")
    nonce = os.urandom(NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, data, None)


def decrypt(key, blob):
    """Inverse of ``encrypt``; raises InvalidTag if the ciphertext or tag was altered."""
    return AESGCM(key).decrypt(blob[:NONCE_BYTES], blob[NONCE_BYTES:], None)
