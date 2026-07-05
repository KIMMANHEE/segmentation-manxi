"""실시간 검사용 입력 추상화 `ImageSource` (기획서 IMG-02/03).

- ListSource: 저장 이미지 재생(시뮬레이션 모드, SYS-09) 및 배치 추론용
- FolderWatchSource: 폴더 감시 — 신규 파일 생성 감지 후 쓰기완료(크기 안정화) 확인
- GrabberSDKSource: 프레임그래버 직결 확장점 (인터페이스만, Phase 2)
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .image_io import SUPPORTED_EXTENSIONS, load_image


class ImageSource(ABC):
    """이미지 공급 인터페이스. (image_id, ndarray) 스트림을 생성한다."""

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]: ...

    def close(self) -> None:  # 하위 구현이 필요 시 오버라이드
        pass


class ListSource(ImageSource):
    """파일 목록/폴더 일괄 로드 (IMG-02 ①②). 시뮬레이션 재생에도 사용."""

    def __init__(self, paths: list[str | Path] | None = None,
                 folder: str | Path | None = None, recursive: bool = True):
        files: list[Path] = [Path(p) for p in (paths or [])]
        if folder:
            it = Path(folder).rglob("*") if recursive else Path(folder).glob("*")
            files += sorted(p for p in it if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        self.files = files

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        for p in self.files:
            yield p.stem, load_image(p)

    def __len__(self) -> int:
        return len(self.files)


class FolderWatchSource(ImageSource):
    """폴더 감시 모드 (IMG-02 ③).

    폴링 기반 감시(플랫폼 독립)로 신규 파일을 감지하고, 파일 크기가 두 번의
    확인 사이에 안정화되면 쓰기완료로 판단해 큐에 투입한다. `.tmp` 확장자는
    rename 규약(쓰기 완료 후 최종 확장자로 rename)에 따라 무시한다.
    """

    def __init__(self, folder: str | Path, poll_interval: float = 0.05,
                 stable_checks: int = 2, stop_after_idle: float | None = None):
        self.folder = Path(folder)
        self.poll_interval = poll_interval
        self.stable_checks = stable_checks
        self.stop_after_idle = stop_after_idle
        self._seen: set[Path] = set()
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def _wait_write_complete(self, path: Path) -> bool:
        last_size, stable = -1, 0
        for _ in range(200):
            if not path.exists():
                return False
            size = path.stat().st_size
            if size == last_size and size > 0:
                stable += 1
                if stable >= self.stable_checks:
                    return True
            else:
                stable = 0
            last_size = size
            time.sleep(self.poll_interval)
        return False

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        idle_since = time.monotonic()
        while not self._stopped:
            new_files = sorted(
                p for p in self.folder.glob("*")
                if p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in self._seen
            )
            if new_files:
                idle_since = time.monotonic()
            for p in new_files:
                self._seen.add(p)
                if self._wait_write_complete(p):
                    yield p.stem, load_image(p)
            if self.stop_after_idle and time.monotonic() - idle_since > self.stop_after_idle:
                return
            time.sleep(self.poll_interval)


class GrabberSDKSource(ImageSource):
    """프레임그래버 SDK 어댑터 확장점 (IMG-03, Phase 2).

    실제 SDK 연동 시 zero-copy 수신(공유메모리/pinned buffer)을 목표로
    이 클래스를 상속 구현한다.
    """

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        raise NotImplementedError("그래버 SDK 연동은 Phase 2에서 구현 (인터페이스만 정의)")
