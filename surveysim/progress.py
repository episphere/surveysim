"""Small progress-reporting helpers for long surveysim workflows.

The package stays silent by default and does not require a progress-bar
dependency.  When enabled, interactive terminals use tqdm if it is available;
non-interactive output falls back to periodic text logs.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from typing import Any, TextIO


class ProgressReporter:
    """Opt-in progress reporter used by fit, simulate and validate."""

    def __init__(
        self,
        enabled: bool = False,
        *,
        style: str = "auto",
        file: TextIO | None = None,
    ):
        if style not in {"auto", "bar", "log"}:
            raise ValueError("progress style must be 'auto', 'bar' or 'log'")
        self.enabled = bool(enabled)
        self.style = style
        self.file = file if file is not None else sys.stderr

    def write(self, message: str) -> None:
        if not self.enabled:
            return
        tqdm_cls = self._tqdm_cls()
        if tqdm_cls is not None:
            tqdm_cls.write(message, file=self.file)
        else:
            print(message, file=self.file, flush=True)

    def bar(
        self,
        *,
        total: int | None,
        desc: str,
        unit: str = "it",
        leave: bool = True,
        log_every: int | None = None,
    ):
        if not self.enabled:
            return _NullProgressBar()
        tqdm_cls = self._tqdm_cls()
        if tqdm_cls is not None:
            return _TqdmProgressBar(
                tqdm_cls, total=total, desc=desc, unit=unit, file=self.file,
                leave=leave,
            )
        return _LogProgressBar(self, total=total, desc=desc, unit=unit, every=log_every)

    def iter(
        self,
        iterable: Iterable[Any],
        *,
        total: int | None = None,
        desc: str,
        unit: str = "it",
    ) -> Iterator[Any]:
        if total is None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        with self.bar(total=total, desc=desc, unit=unit) as bar:
            for item in iterable:
                yield item
                bar.update(1)

    def _tqdm_cls(self):
        if not self.enabled or self.style == "log":
            return None
        if self.style == "auto" and not _isatty(self.file):
            return None
        try:
            from tqdm.auto import tqdm
        except Exception:
            return None
        return tqdm


def make_progress(option: Any = None, *, verbose: bool = False) -> ProgressReporter:
    """Normalize public progress options into a reporter instance.

    Accepted options:
    * ``None`` - enabled only when ``verbose`` is true;
    * ``True`` / ``False`` - enable or disable auto progress;
    * ``"auto"`` / ``"bar"`` / ``"log"`` - choose an output style;
    * ``ProgressReporter`` - reuse a preconfigured reporter.
    """

    if isinstance(option, ProgressReporter):
        return option

    enabled = bool(verbose) if option is None else bool(option)
    style = "auto"
    if isinstance(option, str):
        normalized = option.strip().lower()
        if normalized in {"0", "false", "off", "none", "no", "silent"}:
            enabled = False
        elif normalized in {"1", "true", "on", "yes", "auto"}:
            enabled = True
            style = "auto"
        elif normalized in {"bar", "bars", "tqdm"}:
            enabled = True
            style = "bar"
        elif normalized in {"log", "logs", "text", "plain"}:
            enabled = True
            style = "log"
        else:
            raise ValueError("progress must be a boolean, 'auto', 'bar', 'log' or 'off'")

    return ProgressReporter(enabled=enabled, style=style)


def _isatty(file: TextIO) -> bool:
    try:
        return bool(file.isatty())
    except Exception:
        return False


class _NullProgressBar:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def update(self, amount: int = 1, detail: str | None = None) -> None:
        return None


class _TqdmProgressBar:
    def __init__(
        self,
        tqdm_cls,
        *,
        total: int | None,
        desc: str,
        unit: str,
        file: TextIO,
        leave: bool,
    ):
        self.tqdm_cls = tqdm_cls
        self.total = total
        self.desc = desc
        self.unit = unit
        self.file = file
        self.leave = leave
        self._bar = None

    def __enter__(self):
        self._bar = self.tqdm_cls(
            total=self.total,
            desc=self.desc,
            unit=self.unit,
            file=self.file,
            leave=self.leave,
        )
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._bar is not None:
            self._bar.close()
        return False

    def update(self, amount: int = 1, detail: str | None = None) -> None:
        if self._bar is None:
            return
        if detail:
            self._bar.set_postfix_str(detail)
        self._bar.update(amount)


class _LogProgressBar:
    def __init__(
        self,
        reporter: ProgressReporter,
        *,
        total: int | None,
        desc: str,
        unit: str,
        every: int | None = None,
    ):
        self.reporter = reporter
        self.total = total
        self.desc = desc
        self.unit = unit
        self.count = 0
        self._last_emitted = 0
        self._detail: str | None = None
        self._closed = False
        self._every = max(1, int(every)) if every is not None else max(1, (total or 20) // 20)

    def __enter__(self):
        if self.total is None:
            self.reporter.write(f"{self.desc}: starting")
        else:
            self.reporter.write(f"{self.desc}: 0/{self.total} {self.unit}")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def update(self, amount: int = 1, detail: str | None = None) -> None:
        self.count += amount
        if detail:
            self._detail = detail
        should_emit = self.total is None or self.count >= self.total
        should_emit = should_emit or self.count - self._last_emitted >= self._every
        if should_emit:
            self._emit()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.count != self._last_emitted or (self.total is not None and self.count < self.total):
            self._emit(done=True)

    def _emit(self, *, done: bool = False) -> None:
        detail = f" ({self._detail})" if self._detail else ""
        if self.total is None:
            status = f"{self.count} {self.unit}"
        else:
            status = f"{min(self.count, self.total)}/{self.total} {self.unit}"
        prefix = "done: " if done else ""
        self.reporter.write(f"{self.desc}: {prefix}{status}{detail}")
        self._last_emitted = self.count
