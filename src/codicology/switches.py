"""Run-wide switches the command line sets once and every part of a build
reads (as switches.CACHE_ONLY), plus the counts kept for the closing report.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .opinions import SecondOpinion, ThirdOpinion

# --second-reader: set for the whole run or not at all.
SECOND_OPINION: "SecondOpinion | None" = None
THIRD_OPINION: "ThirdOpinion | None" = None

# --cache-only: this run reads no page.
CACHE_ONLY = False

# --read-as-empty: pages by name (page_0005) taken as read empty, since the
# cache never keeps an empty reading. Applies only where the cache has none.
READ_AS_EMPTY: "frozenset[str]" = frozenset()
TAKEN_AS_EMPTY: "list[str]" = []

# Pages sent to the recogniser on this run, counting a page sent twice twice.
READ_THIS_RUN = {"pages": 0}

# Written into the package as <meta name="codicology:build">.
BUILD_NOTE: "str | None" = None

# Decides nothing; it exists so unwitnessed checks are counted and reported.
WITNESS_WAIVED = False

UNWITNESSED = {"fabrication": 0, "blank": 0}
