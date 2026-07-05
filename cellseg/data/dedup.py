"""중복/near-duplicate 탐지 (기획서 DST-05).

pHash(DCT 기반 perceptual hash)로 유사 이미지를 그룹핑해 과대표집과 라벨
낭비를 방지한다. 외부 의존 없이 numpy/scipy DCT로 구현.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.fft import dctn


def phash(image: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """64bit perceptual hash. 저주파 DCT 계수의 중앙값 초과 여부 비트맵."""
    size = hash_size * highfreq_factor
    # 평균 풀링으로 size×size 축소 (비율 무시 — 지문 목적)
    h, w = image.shape
    ys = (np.arange(size + 1) * h // size)
    xs = (np.arange(size + 1) * w // size)
    small = np.empty((size, size), np.float32)
    for i in range(size):
        for j in range(size):
            block = image[ys[i]:max(ys[i] + 1, ys[i + 1]),
                          xs[j]:max(xs[j] + 1, xs[j + 1])]
            small[i, j] = float(block.mean())
    coeffs = dctn(small, norm="ortho")[:hash_size, :hash_size]
    flat = coeffs.flatten()
    med = np.median(flat[1:])  # DC 성분 제외 중앙값
    bits = flat > med
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def group_near_duplicates(
    hashes: dict[str, int], max_distance: int = 4,
) -> list[list[str]]:
    """해밍 거리 ≤ max_distance인 이미지들을 그룹핑 (union-find).

    반환: 2장 이상인 그룹 목록 (그룹 내 첫 장만 라벨링 대상으로 권장).

    주의: 동일 제품 셀은 전역 구도가 본질적으로 유사해 임계값이 크면
    전부 병합된다. 운영에서는 lot 내 근접 프레임 중복 제거 용도로
    보수적 임계값(≤4)을 권장하며, 값은 클래스 통계(DST-03)로 검증한다.
    """
    ids = sorted(hashes)
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if hamming(hashes[a], hashes[b]) <= max_distance:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    groups: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values() if len(g) >= 2]
