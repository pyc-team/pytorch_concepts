"""
Input/output utilities for data handling.

This module provides utilities for downloading, extracting, and saving/loading
data files, including support for zip/tar archives and pickle files.
"""
import os
import pickle
import tarfile
import urllib.request
import urllib.error
import zipfile
import logging
from typing import Any, Mapping, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)


def extract_zip(path: str, folder: str):
    """
    Extract a zip archive to a specific folder.

    Args:
        path: The path to the zip archive.
        folder: The destination folder.
    """
    logger.info(f"Extracting {path}")
    with zipfile.ZipFile(path, 'r') as f:
        f.extractall(folder)


# Refuse archive members that would land outside the destination (CVE-2007-4559);
# the filter is missing from Python versions before 3.10.12.
TAR_FILTER = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}


def extract_tar(path: str, folder: str, verbose: bool = True):
    """
    Extract a tar (or tar.gz) archive to a specific folder.

    Args:
        path: The path to the tar(gz) archive.
        folder: The destination folder.
        verbose: If False, will not show progress bars (default: True).
    """
    logger.info(f"Extracting {path}")
    with tarfile.open(path, 'r') as tar:
        for member in tqdm(iterable=tar.getmembers(),
                           total=len(tar.getmembers()),
                           disable=not verbose):
            tar.extract(member=member, path=folder, **TAR_FILTER)


def save_pickle(obj: Any, filename: str) -> str:
    """
    Save object to file as pickle.

    Args:
        obj: Object to be saved.
        filename: Where to save the file.

    Returns:
        str: The absolute path to the saved pickle.
    """
    abspath = os.path.abspath(filename)
    directory = os.path.dirname(abspath)
    os.makedirs(directory, exist_ok=True)
    with open(abspath, 'wb') as fp:
        pickle.dump(obj, fp)
    return abspath


def load_pickle(filename: str) -> Any:
    """
    Load object from pickle file.

    Args:
        filename: The absolute path to the saved pickle.

    Returns:
        Any: The loaded object.
    """
    with open(filename, 'rb') as fp:
        data = pickle.load(fp)
    return data


class DownloadProgressBar(tqdm):
    """
    Progress bar for file downloads.

    Extends tqdm to show download progress with file size information.
    Adapted from https://stackoverflow.com/a/53877507
    """

    def update_to(self, b=1, bsize=1, tsize=None):
        """
        Update progress bar based on download progress.

        Args:
            b: Number of blocks transferred so far (default: 1).
            bsize: Size of each block in bytes (default: 1).
            tsize: Total size in blocks (default: None).
        """
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url: str,
                    folder: str,
                    filename: Optional[str] = None,
                    headers: Optional[Mapping[str, str]] = None,
                    verbose: bool = True):
    r"""Downloads the content of an URL to a specific folder.

    Args:
        url (string): The url.
        folder (string): The folder.
        filename (string, optional): The filename. If :obj:`None`, inferred from
            url.
        headers (mapping, optional): HTTP headers sent with the request.
        verbose (bool, optional): If :obj:`False`, will not show progress bars.
            (default: :obj:`True`)
    """
    if filename is None:
        filename = url.rpartition('/')[2].split('?')[0]
    path = os.path.join(folder, filename)

    if os.path.exists(path):
        logger.info(f'Using existing file {filename}')
        return path

    logger.info(f'Downloading {url}')

    os.makedirs(folder, exist_ok=True)

    # Written under another name until complete, so that an interrupted download
    # is not taken for an existing file next time.
    partial = path + ".part"
    request = urllib.request.Request(url, headers=dict(headers or {}))
    with urllib.request.urlopen(request) as response:
        total = response.headers.get("Content-Length")
        with DownloadProgressBar(
            total=int(total) if total is not None else None,
            unit='B',
            unit_scale=True,
            miniters=1,
            desc=url.split('/')[-1],
            disable=not verbose,
        ) as progress:
            with open(partial, "wb") as file:
                while chunk := response.read(1024 * 1024):
                    file.write(chunk)
                    progress.update(len(chunk))
    if total is not None and os.path.getsize(partial) != int(total):
        size = os.path.getsize(partial)
        os.remove(partial)
        raise IOError(f"Download of {url} stopped after {size} of {total} bytes.")
    os.replace(partial, path)
    return path


def zip_is_valid(path: str) -> bool:
    """Return True if *path* is a structurally valid zip with correct CRCs."""
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()  # returns first bad filename or None
        return bad is None
    except zipfile.BadZipFile:
        return False


def wget_available() -> bool:
    import shutil as _shutil
    return _shutil.which("wget") is not None


def download_url_wget(
    url: str,
    dest: str,
    headers: Optional[Mapping[str, str]] = None,
) -> None:
    """Download *url* to *dest*.

    Uses ``wget --continue`` when available (handles large files and
    network interruptions much better than urllib).  Falls back to a
    pure-Python streaming download with ``Range`` resume support. ``headers``
    are sent with either implementation when provided.
    """
    if wget_available():
        import subprocess
        print(f"\nDownloading {os.path.basename(dest)} via wget ...")
        command = [
            "wget",
            "--continue",          # resume partial downloads
            "--tries=10",          # retry up to 10 times on error
            "--retry-connrefused",
            "--waitretry=5",       # wait 5 s between retries
            "--show-progress",
        ]
        for name, value in (headers or {}).items():
            if name.lower() == "user-agent":
                command.extend(["--user-agent", value])
            else:
                command.extend(["--header", f"{name}: {value}"])
        command.extend(["-O", dest, url])
        subprocess.run(command, check=True)
    else:
        downloaded = os.path.getsize(dest) if os.path.exists(dest) else 0
        req = urllib.request.Request(
            url,
            headers={**(headers or {}), "Range": f"bytes={downloaded}-"},
        )
        try:
            r = urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # Range Not Satisfiable -> file already fully downloaded
                print(f"{os.path.basename(dest)} already downloaded.")
                return
            raise
        with r:
            if r.status != 206:  # the server ignored the Range and sends it all
                downloaded = 0
            total = downloaded + int(r.headers.get("Content-Length", 0))
            print(f"\nDownloading {os.path.basename(dest)} ({total / 1e9:.2f} GB)")
            with open(dest, "ab" if downloaded else "wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if not total:  # size unknown
                        continue
                    pct = downloaded / total * 100
                    bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
                    print(f"\r  [{bar}] {pct:.1f}%  {downloaded/1e9:.2f}/{total/1e9:.2f} GB", end="")
        print()
