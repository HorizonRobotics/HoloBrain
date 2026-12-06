# Project HoloBrain
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Shared HTTP downloads with atomic writes and response-length validation."""

import logging
import os
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests
from filelock import FileLock

logger = logging.getLogger(__name__)
_TIMEOUT = (30, 120)


class _DirectoryLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def _check_content_length(response: requests.Response) -> None:
    # Older urllib3 versions may accept a prematurely closed HTTP body.
    # raw.tell() counts wire bytes even when iter_content decompresses them.
    expected = response.headers.get("Content-Length")
    received = response.raw.tell()
    if expected is not None and received != int(expected):
        raise OSError(
            f"Incomplete HTTP response from {response.url}: "
            f"expected {expected} bytes, received {received}"
        )


def _download_to_file(
    url: str, target: Path, *, session: requests.Session | None = None
) -> None:
    """Publish a file only after the entire HTTP response is on disk."""
    target.parent.mkdir(parents=True, exist_ok=True)
    get = requests.get if session is None else session.get
    logger.info("Downloading %s to %s", url, target)
    with tempfile.NamedTemporaryFile(
        delete=False, prefix=".download-", dir=target.parent
    ) as stream:
        temporary = Path(stream.name)
        try:
            with get(url, stream=True, timeout=_TIMEOUT) as response:
                response.raise_for_status()
                for chunk in response.iter_content(8 * 1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                _check_content_length(response)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def download_file(
    url: str,
    file_name: str | os.PathLike,
    timeout: int = 1800,
    *,
    force_download: bool = False,
) -> None:
    """Download atomically, reusing existing files unless forced.

    ``timeout`` retains the existing file-lock timeout in seconds. HTTP
    requests use separate 30-second connect and 120-second read timeouts.
    Failed or truncated responses never replace an existing cached file.
    """
    target = Path(file_name)
    if not force_download and target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=timeout):
        if not force_download and target.exists():
            return
        _download_to_file(url, target)


def download_http_directory(input_dir: str, destination: str) -> None:
    """Download an HTTP(S) directory recursively into a caller-owned directory.

    PFS listings include parent links, sorting queries and fragments. Only
    descendants of each resolved directory are download resources. Redirected
    subdirectories retain their original relative path in the destination.
    """
    root = urlsplit(input_dir)
    root = root._replace(path=root.path.rstrip("/") + "/", fragment="")
    pending = [(root.geturl(), Path(), frozenset())]
    visited = set()
    files = 0
    with requests.Session() as session:
        while pending:
            directory, prefix, ancestors = pending.pop()
            with session.get(directory, timeout=_TIMEOUT) as response:
                response.raise_for_status()
                resolved = urlsplit(response.url)
                resolved = resolved._replace(
                    path=resolved.path.rstrip("/") + "/", fragment=""
                )
                directory_path = unquote(resolved.path)
                identity = (resolved.scheme, resolved.netloc, directory_path)
                if identity in ancestors:
                    raise ValueError(
                        f"HTTP directory redirect cycle at {response.url}"
                    )
                listing = _DirectoryLinks()
                listing.feed(response.text)
                _check_content_length(response)
            for href in listing.links:
                url = urlsplit(urljoin(resolved.geturl(), href))
                path = unquote(url.path)
                if (url.scheme, url.netloc) != (
                    resolved.scheme,
                    resolved.netloc,
                ) or not path.startswith(directory_path):
                    continue
                relative = path[len(directory_path) :].rstrip("/")
                if not relative:
                    continue
                if any(p in ("", ".", "..") for p in relative.split("/")):
                    raise ValueError(f"Unsafe checkpoint link: {href!r}")
                relative = prefix / relative
                if relative in visited:
                    continue
                visited.add(relative)
                url = url._replace(fragment="")
                if path.endswith("/"):
                    pending.append(
                        (url.geturl(), relative, ancestors | {identity})
                    )
                    continue
                target = Path(destination) / relative
                # The caller owns this directory; no persistent cache locks
                # or previously downloaded files are reused here.
                _download_to_file(url.geturl(), target, session=session)
                files += 1
    if not files:
        raise ValueError(
            f"No files listed at {input_dir}; "
            "HTTP directory downloads require a browsable directory."
        )
