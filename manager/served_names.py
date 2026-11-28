"""The name each planned instance is served under (logic).

A model is served under its catalog served name; when that name is already served, the deployment gets the lowest
free numbered name `<served name>-2`, `-3`, ... (README §3 部署前核算, §4 路由). One name space for every kind, as
the catalog's served names are unique across kinds.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence, Set


def numbered(base: str, n: int) -> str:
    """The n-th name of `base`: the base itself first, then base-2, base-3, ..."""
    if n < 1:
        raise ValueError(f"a served name is numbered from 1, got {n}")
    return base if n == 1 else f"{base}-{n}"


def assign(bases: Sequence[str], *, taken: Iterable[str], reserved: Set[str]) -> list[str]:
    """For each base in order, the lowest numbered name that is not `taken` (served by another machine) and not
    given to an earlier base of this call. A numbered name (n >= 2) is never one of `reserved` (the catalog's
    served names): that name belongs to its own model."""
    used = set(taken)
    names: list[str] = []
    for base in bases:
        n = 1
        while numbered(base, n) in used or (n > 1 and numbered(base, n) in reserved):
            n += 1
        name = numbered(base, n)
        used.add(name)
        names.append(name)
    return names
