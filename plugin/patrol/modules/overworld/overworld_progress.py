import re
from functools import lru_cache

LOOT_NAME_ALIASES = {
    "嗨暗掠影": "晦暗掠影",
    "范昧絮语": "茫昧絮语",
    "茫味絮语": "茫昧絮语",
}
ITEM = re.compile(r"^(.+?)\s*[×xX＊*]\s*(\d[\d,，]*)$")
UNREAD_QUANTITY = re.compile(r"\s*[×xX＊*]\s*[^\u4e00-\u9fff]{0,8}$")


def loot_rows(hits):
    """Parse only the pickup list ROI; OCR sometimes splits the trailing quantity."""
    rows = []
    for hit in sorted(hits, key=lambda h: (h.y, h.x)):
        if hit.score < 0.76:
            continue
        if not rows or abs(hit.y - rows[-1][0].y) > 0.012:
            rows.append([])
        rows[-1].append(hit)
    result = []
    for row in rows:
        label = "".join(h.text.strip() for h in sorted(row, key=lambda h: h.x)).strip()
        match = ITEM.fullmatch(label)
        name = (match[1] if match else UNREAD_QUANTITY.sub("", label)).strip()
        # Verified spellings on the native pickup panel. These specific OCR
        # confusions otherwise make a stationary row appear to be a new drop.
        if re.fullmatch(r"U[-‐－][O0]{2}NE", name, re.IGNORECASE):
            name = "U-00NE"
        elif name in {"情谬絮语", "谬絮语"}:
            name = "悖谬絮语"
        elif name in {"德色掠影", "色掠影"}:
            name = "褪色掠影"
        elif name == "模数符":
            name = "模糊数符"
        elif re.fullmatch(r"(?:\d?甲|电|申)硬[币市]", name):
            name = "甲硬币"
        elif name == "喝念幻妄":
            name = "渴念幻妄"
        elif name == "失落絮语·":
            name = "失落絮语"
        elif name in LOOT_NAME_ALIASES:
            name = LOOT_NAME_ALIASES[name]
        elif name in {"渴念幻宴", "悬想幻宴"}:
            name = name[:-1] + "妄"
        elif re.fullmatch(r"[Ll][vV]?\.?\s*\d+", name):
            continue
        if not 2 <= len(name) <= 40 or not re.search(r"[A-Za-z\u4e00-\u9fff]", name):
            continue
        amount = int(match[2].replace(",", "").replace("，", "")) if match else None
        result.append((name, amount if amount and amount > 0 else None))
    return result


class LootFeed:
    """The game's oldest rows scroll upward. Consume only the new suffix."""

    def __init__(self, current):
        self.current = current
        self.empty_frames = 0
        self.candidate = None
        self.added = []

    def observe(self, rows, *, verified=False, starts_at_top=True):
        self.added = []
        previous = [tuple(row) for row in self.current.get("feed", [])]
        if not rows:
            self.empty_frames += 1
            self.candidate = None
            if self.empty_frames >= 2 and previous:
                self.current["feed"] = []
                return True
            return False
        self.empty_frames = 0
        tentative = self.candidate or []
        self.candidate = list(rows)
        if not verified and not self.overlap(tentative, rows):
            return False

        # OCR can temporarily omit a middle row as the list slides. Align
        # occurrences in order; two equal stacked rewards still occupy two slots.
        @lru_cache(None)
        def align(i, j):
            if i == len(previous) or j == len(rows):
                return ()
            options = [align(i + 1, j), align(i, j + 1)]
            a, u = previous[i]
            b, v = rows[j]
            if a == b and (u == v or None in (u, v)):
                options.append(((i, j), *align(i + 1, j + 1)))
            return max(
                options,
                key=lambda pairs: (len(pairs), tuple(-n for _, n in pairs), tuple(k for k, _ in pairs)),
            )

        pairs = align(0, 0)
        visible = list(previous)
        for i, j in pairs:
            name, old = previous[i]
            _, amount = rows[j]
            if old is None and amount is not None:
                if name in self.current["unread"]:
                    self.current["unread"].remove(name)
                self.added.append((name, amount))
                visible[i] = (name, amount)
        matched = {j for _, j in pairs}
        for j in reversed(range(len(rows))):
            if j in matched:
                continue
            name, amount = rows[j]
            insert_at = next((i for i, k in pairs if k > j), len(previous))
            visible.insert(insert_at, (name, amount))
            if amount is None:
                self.current["unread"].append(name)
            else:
                self.added.insert(0, (name, amount))
        for name, amount in self.added:
            counts = self.current["materials"]
            counts[name] = counts.get(name, 0) + amount
        # Two surviving rows and a newly appended bottom row confirm a scroll.
        # Retaining the departed prefix can hide a later identical coin stack.
        if (
            starts_at_top
            and len(pairs) >= 2
            and pairs[0][1] == 0
            and pairs[-1][1] < len(rows) - 1
            and len({rows[j] for _, j in pairs}) >= 2
        ):
            visible = visible[pairs[0][0] :]
        self.current["feed"] = [list(row) for row in visible[-12:]]
        return self.current["feed"] != [list(row) for row in previous]

    @staticmethod
    def overlap(old, new):
        for size in range(min(len(old), len(new)), 0, -1):
            if all(
                a == b and (u == v or None in (u, v)) for (a, u), (b, v) in zip(old[-size:], new[:size])
            ):
                return size
        return 0
