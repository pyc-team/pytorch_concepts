"""Guards for every test session (tests/ and the library's doctests): no test
reaches the network or writes to the user's dataset cache."""
import os
import socket
import tempfile

# A dataset built without a root goes to PYC_CACHE: point it at a throwaway
# folder before torch_concepts.env reads it.
os.environ["PYC_CACHE"] = tempfile.mkdtemp(prefix="pyc-tests-")

_connect = socket.socket.connect


def _local_only(sock, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"tests must not use the network (tried {address}): "
                           "use local files, a local server or a fake")
    return _connect(sock, address)


socket.socket.connect = _local_only
