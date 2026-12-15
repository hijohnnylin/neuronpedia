"""A dropped HuggingFace download is retried instead of failing startup."""

from pathlib import Path

import pytest

import nla_inference


class _FlakyDownload:
    """A `snapshot_download` stand-in that fails `failures` times, then returns a path."""

    def __init__(self, failures: int, path: str) -> None:
        self.failures = failures
        self.path = path
        self.calls = 0

    def __call__(self, *_args: object, **_kwargs: object) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("CAS Client Error: error decoding response body")
        return self.path


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nla_inference.time, "sleep", lambda _s: None)


def test_retries_a_transient_download_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FlakyDownload(failures=2, path=str(tmp_path))
    monkeypatch.setattr(nla_inference, "snapshot_download", fake)
    assert nla_inference.resolve_checkpoint_path("org/model") == str(tmp_path)
    assert fake.calls == 3


def test_raises_after_the_last_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FlakyDownload(failures=99, path=str(tmp_path))
    monkeypatch.setattr(nla_inference, "snapshot_download", fake)
    with pytest.raises(RuntimeError, match="CAS Client Error"):
        nla_inference.resolve_checkpoint_path("org/model")
    assert fake.calls == nla_inference._DOWNLOAD_ATTEMPTS


def test_downloads_only_the_named_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ar").mkdir()
    calls: list[dict] = []

    def fake(repo: str, **kwargs: object) -> str:
        calls.append({"repo": repo, **kwargs})
        return str(tmp_path)

    monkeypatch.setattr(nla_inference, "snapshot_download", fake)
    assert nla_inference.resolve_checkpoint_path("org/model:ar") == str(tmp_path / "ar")
    assert calls == [{"repo": "org/model", "allow_patterns": ["ar/*"]}]


def test_a_missing_folder_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nla_inference, "snapshot_download", lambda *_a, **_k: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no folder 'ar'"):
        nla_inference.resolve_checkpoint_path("org/model:ar")
