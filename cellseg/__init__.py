"""CellSeg Inspector — 2차전지 셀 외관 결함검사 세그멘테이션 플랫폼."""

__version__ = "0.1.0"

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
CONFIG_ROOT = REPO_ROOT / "configs"
