import socket
from pathlib import Path

from valuation_agent.cli import listen


def test_uses_the_next_free_port_unless_one_is_named():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert listen(lambda *_: None, port) is None
    server = listen(lambda *_: None, None)
    try:
        assert 8000 <= int(server.effective_port) < 8020 and server.effective_host == "127.0.0.1"
    finally:
        server.close()


def test_text_files_state_their_encoding():
    """Windows would otherwise use one without a rupee sign."""
    for f in (Path(__file__).parent.parent / "valuation_agent").rglob("*.py"):
        for line in f.read_text(encoding="utf-8").splitlines():
            assert ".read_text()" not in line, f"{f.name}: {line}"
