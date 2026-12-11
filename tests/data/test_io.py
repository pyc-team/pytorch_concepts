"""Tests for data I/O utilities.

Downloads are served by a local HTTP server on 127.0.0.1 (see ``server``), so
the real urllib / wget code runs without reaching the network.
"""
import http.server
import io
import os
import shutil
import subprocess
import tarfile
import threading
import urllib.error
import zipfile
from urllib.parse import urlsplit

import pytest

from torch_concepts.data import io as data_io
from torch_concepts.data.io import (
    extract_zip,
    extract_tar,
    save_pickle,
    load_pickle,
    download_url,
    download_url_wget,
    zip_is_valid,
    wget_available,
    DownloadProgressBar,
)

# Binary, and not a multiple of the 1 MiB read size nor of any block size.
PAYLOAD = bytes(range(256)) * 40 + b"tail"


class _Handler(http.server.BaseHTTPRequestHandler):
    """Serves ``server.files`` with ``Range`` support. ``server.mode`` makes it
    misbehave like real servers do: ``'ignore_range'`` (200 + full body),
    ``'no_length'`` (no Content-Length) or ``'truncated'`` (the connection drops
    halfway through the advertised length)."""

    def do_GET(self):
        srv = self.server
        srv.requests.append(dict(self.headers))
        body = srv.files.get(urlsplit(self.path).path)
        if body is None:
            return self.send_error(404)
        requested = self.headers.get("Range")
        if requested and srv.mode != "ignore_range":
            start = int(requested.removeprefix("bytes=").split("-")[0])
            if start >= len(body):
                return self.send_error(416)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            body = body[start:]
        else:
            self.send_response(200)
        if srv.mode != "no_length":
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if srv.mode == "truncated" else body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.files, srv.requests, srv.mode = {"/data/file.bin": PAYLOAD}, [], "normal"
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


class TestPickle:
    """Test pickle save/load functionality."""

    def test_save_and_load_pickle(self, tmp_path):
        data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        filepath = tmp_path / "test.pkl"
        saved_path = save_pickle(data, str(filepath))
        assert saved_path == os.path.abspath(filepath)
        assert load_pickle(saved_path) == data

    def test_save_pickle_creates_directory(self, tmp_path):
        filepath = tmp_path / "subdir" / "nested" / "test.pkl"
        saved_path = save_pickle([1, 2, 3], str(filepath))
        assert load_pickle(saved_path) == [1, 2, 3]


# ---------------------------------------------------------------------------
# Archives
# ---------------------------------------------------------------------------

def _make_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:  # stored: the payload is findable in the bytes
        for name, data in members.items():
            zf.writestr(name, data)


def _make_tar(path, members, mode="w"):
    with tarfile.open(path, mode) as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


MEMBERS = {"file1.txt": b"content1", "dir/sub/file2.bin": PAYLOAD}


def _assert_extracted(folder):
    for name, data in MEMBERS.items():
        assert (folder / name).read_bytes() == data


class TestExtract:

    def test_extract_zip(self, tmp_path):
        _make_zip(tmp_path / "a.zip", MEMBERS)
        extract_zip(str(tmp_path / "a.zip"), str(tmp_path / "out"))
        _assert_extracted(tmp_path / "out")

    @pytest.mark.parametrize("mode", ["w", "w:gz", "w:bz2", "w:xz"])
    def test_extract_tar_detects_compression(self, tmp_path, mode):
        _make_tar(tmp_path / "a.tar", MEMBERS, mode)
        extract_tar(str(tmp_path / "a.tar"), str(tmp_path / "out"), verbose=False)
        _assert_extracted(tmp_path / "out")

    @pytest.mark.parametrize("kind", ["zip", "tar"])
    def test_extraction_replaces_stale_files(self, tmp_path, kind):
        """Re-extracting over an earlier, partial extraction must not keep the old bytes."""
        out = tmp_path / "out"
        (out / "dir" / "sub").mkdir(parents=True)
        (out / "dir" / "sub" / "file2.bin").write_bytes(b"stale")
        archive = tmp_path / f"a.{kind}"
        if kind == "zip":
            _make_zip(archive, MEMBERS)
            extract_zip(str(archive), str(out))
        else:
            _make_tar(archive, MEMBERS)
            extract_tar(str(archive), str(out), verbose=False)
        _assert_extracted(out)

    @pytest.mark.parametrize("kind", [
        "zip",
        "tar",
    ])
    def test_member_cannot_escape_destination(self, tmp_path, kind):
        archive, out = tmp_path / f"evil.{kind}", tmp_path / "out"
        out.mkdir()  # datasets extract into their existing root folder
        members = {"../escaped.txt": b"pwned", "ok.txt": b"ok"}
        try:
            if kind == "zip":
                _make_zip(archive, members)
                extract_zip(str(archive), str(out))
            else:
                _make_tar(archive, members)
                extract_tar(str(archive), str(out), verbose=False)
        except Exception:
            pass  # refusing the archive is fine; writing outside `out` is not
        assert not (tmp_path / "escaped.txt").exists()

    @staticmethod
    def _truncated(path, data):
        path.write_bytes(data[: len(data) // 2])

    @pytest.mark.parametrize("corruption", ["truncated", "bad_crc", "not_a_zip"])
    def test_corrupted_zip_is_invalid_and_refused(self, tmp_path, corruption):
        path = tmp_path / "a.zip"
        _make_zip(path, MEMBERS)
        data = bytearray(path.read_bytes())
        if corruption == "truncated":
            self._truncated(path, data)
        elif corruption == "bad_crc":  # structurally valid, wrong content
            data[data.find(b"content1")] ^= 0xFF
            path.write_bytes(bytes(data))
        else:
            path.write_bytes(b"this is not a zip file at all")
        assert zip_is_valid(str(path)) is False
        with pytest.raises(zipfile.BadZipFile):
            extract_zip(str(path), str(tmp_path / "out"))

    def test_valid_zip(self, tmp_path):
        _make_zip(tmp_path / "a.zip", MEMBERS)
        assert zip_is_valid(str(tmp_path / "a.zip")) is True

    @pytest.mark.parametrize("mode", ["w", "w:gz"])
    def test_truncated_tar_raises(self, tmp_path, mode):
        path = tmp_path / "a.tar"
        _make_tar(path, MEMBERS, mode)
        self._truncated(path, path.read_bytes())
        with pytest.raises((tarfile.ReadError, EOFError)):
            extract_tar(str(path), str(tmp_path / "out"), verbose=False)


# ---------------------------------------------------------------------------
# download_url
# ---------------------------------------------------------------------------

class TestDownloadUrl:

    def test_download_creates_file(self, server, tmp_path):
        """The name is taken from the URL path, without its query string."""
        path = download_url(f"{server.url}/data/file.bin?token=abc", str(tmp_path), verbose=False)
        assert path == str(tmp_path / "file.bin")
        assert (tmp_path / "file.bin").read_bytes() == PAYLOAD

    def test_download_custom_filename(self, server, tmp_path):
        folder = tmp_path / "not" / "yet" / "there"
        path = download_url(f"{server.url}/data/file.bin", str(folder),
                            filename="custom.bin", verbose=False)
        assert path == str(folder / "custom.bin")
        assert (folder / "custom.bin").read_bytes() == PAYLOAD

    def test_download_uses_existing_file(self, server, tmp_path):
        (tmp_path / "file.bin").write_bytes(b"existing content")
        path = download_url(f"{server.url}/data/file.bin", str(tmp_path), verbose=False)
        assert (tmp_path / "file.bin").read_bytes() == b"existing content"
        assert path == str(tmp_path / "file.bin")
        assert server.requests == []  # the server was never asked

    def test_headers_are_sent(self, server, tmp_path):
        headers = {"Authorization": "Bearer t0k3n", "User-Agent": "pyc-tests"}
        download_url(f"{server.url}/data/file.bin", str(tmp_path), headers=headers, verbose=False)
        assert {k: server.requests[0][k] for k in headers} == headers

    def test_response_without_content_length(self, server, tmp_path):
        server.mode = "no_length"
        download_url(f"{server.url}/data/file.bin", str(tmp_path), verbose=True)
        assert (tmp_path / "file.bin").read_bytes() == PAYLOAD

    def test_http_error_leaves_no_file(self, server, tmp_path):
        with pytest.raises(urllib.error.HTTPError) as error:
            download_url(f"{server.url}/data/missing.bin", str(tmp_path), verbose=False)
        assert error.value.code == 404
        assert not (tmp_path / "missing.bin").exists()

    def test_truncated_response_is_not_kept(self, server, tmp_path):
        server.mode = "truncated"
        try:
            download_url(f"{server.url}/data/file.bin", str(tmp_path), verbose=False)
        except Exception:
            pass  # raising is fine
        target = tmp_path / "file.bin"
        assert not target.exists() or target.read_bytes() == PAYLOAD


# ---------------------------------------------------------------------------
# download_url_wget
# ---------------------------------------------------------------------------

@pytest.fixture
def no_wget(monkeypatch):
    """Force the pure-Python fallback, whatever is installed."""
    monkeypatch.setattr(data_io, "wget_available", lambda: False)


class TestDownloadUrlWget:
    """The pure-Python fallback (Range-based resume) and the wget command."""

    def test_download_creates_file(self, server, tmp_path, no_wget):
        dest = tmp_path / "file.bin"
        download_url_wget(f"{server.url}/data/file.bin", str(dest))
        assert dest.read_bytes() == PAYLOAD
        assert server.requests[0]["Range"] == "bytes=0-"

    def test_download_resume(self, server, tmp_path, no_wget):
        """A partial file is completed from where it stopped, not restarted."""
        dest = tmp_path / "file.bin"
        dest.write_bytes(PAYLOAD[:1000])
        download_url_wget(f"{server.url}/data/file.bin", str(dest))
        assert dest.read_bytes() == PAYLOAD
        assert server.requests[0]["Range"] == "bytes=1000-"

    def test_complete_file_is_left_alone(self, server, tmp_path, no_wget):
        """The server answers 416 to a range past the end: nothing to fetch."""
        dest = tmp_path / "file.bin"
        dest.write_bytes(PAYLOAD)
        download_url_wget(f"{server.url}/data/file.bin", str(dest))
        assert dest.read_bytes() == PAYLOAD

    def test_headers_are_sent_with_the_range(self, server, tmp_path, no_wget):
        download_url_wget(f"{server.url}/data/file.bin", str(tmp_path / "f"),
                          headers={"X-Token": "abc"})
        assert server.requests[0]["X-Token"] == "abc"
        assert server.requests[0]["Range"] == "bytes=0-"

    def test_http_error_propagates(self, server, tmp_path, no_wget):
        with pytest.raises(urllib.error.HTTPError):
            download_url_wget(f"{server.url}/data/missing.bin", str(tmp_path / "f"))
        assert not (tmp_path / "f").exists()

    def test_server_ignoring_range_does_not_corrupt(self, server, tmp_path, no_wget):
        server.mode = "ignore_range"
        dest = tmp_path / "file.bin"
        dest.write_bytes(PAYLOAD[:1000])
        download_url_wget(f"{server.url}/data/file.bin", str(dest))
        assert dest.read_bytes() == PAYLOAD

    def test_response_without_content_length(self, server, tmp_path, no_wget):
        server.mode = "no_length"
        dest = tmp_path / "file.bin"
        download_url_wget(f"{server.url}/data/file.bin", str(dest))
        assert dest.read_bytes() == PAYLOAD

    def test_wget_command_resumes_and_carries_headers(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(data_io, "wget_available", lambda: True)
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
        dest, url = str(tmp_path / "f.bin"), "http://127.0.0.1:1/f.bin"
        download_url_wget(url, dest, headers={"User-Agent": "pyc", "X-Token": "abc"})

        (cmd, kwargs), = calls
        assert cmd[0] == "wget" and "--continue" in cmd
        assert cmd[-3:] == ["-O", dest, url]
        options = list(zip(cmd, cmd[1:]))
        assert ("--user-agent", "pyc") in options
        assert ("--header", "X-Token: abc") in options
        assert not any(v.lower().startswith("user-agent") for k, v in options if k == "--header")
        assert kwargs.get("check") is True  # a failed download must raise

    @pytest.mark.skipif(shutil.which("wget") is None, reason="wget not installed")
    def test_real_wget_resumes_and_sends_headers(self, server, tmp_path):
        dest = tmp_path / "file.bin"
        dest.write_bytes(PAYLOAD[:1000])
        download_url_wget(f"{server.url}/data/file.bin", str(dest),
                          headers={"User-Agent": "pyc-tests", "X-Token": "abc"})
        assert dest.read_bytes() == PAYLOAD
        assert server.requests[-1]["Range"] == "bytes=1000-"
        assert server.requests[-1]["User-Agent"] == "pyc-tests"
        assert server.requests[-1]["X-Token"] == "abc"


class TestWgetAvailable:

    def test_follows_path(self, tmp_path, monkeypatch):
        empty, with_wget = tmp_path / "empty", tmp_path / "bin"
        empty.mkdir()
        with_wget.mkdir()
        (with_wget / "wget").write_text("#!/bin/sh\n")
        (with_wget / "wget").chmod(0o755)
        monkeypatch.setenv("PATH", str(empty))
        assert wget_available() is False
        monkeypatch.setenv("PATH", str(with_wget))
        assert wget_available() is True


class TestDownloadProgressBar:
    """Test DownloadProgressBar.update_to."""

    def test_update_to_sets_total(self):
        with DownloadProgressBar(unit='B', file=io.StringIO()) as bar:
            bar.update_to(b=1, bsize=1, tsize=1024)
            assert bar.total == 1024

    def test_update_to_takes_cumulative_block_counts(self):
        """``b`` counts all blocks so far (urlretrieve's reporthook): the bar
        moves to ``b * bsize``, it does not add it."""
        with DownloadProgressBar(unit='B', file=io.StringIO()) as bar:
            bar.update_to(b=1, bsize=512)
            bar.update_to(b=3, bsize=512)
            assert bar.n == 3 * 512
