import re

from ..common.visual import normalized_text
from ..errors import TaskError

PARTY_COLUMNS = ((0.13, 0.30), (0.30, 0.50), (0.50, 0.72), (0.72, 0.92))


def party_name_slots(hits):
    slots = {}
    for hit in hits:
        name = normalized_text(hit.text)
        # The protagonist uses the player's name, which may contain Latin
        # letters/digits. Keep level labels and preset numbers out of the slots.
        if hit.score < 0.85 or not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff·]{1,20}", name):
            continue
        if not re.search(r"[A-Za-z\u4e00-\u9fff]", name) or re.fullmatch(r"lv[·.]?\d+", name, re.I):
            continue
        if name in {"添加角色", "选择角色", "编队", "快捷编队", "已启用"}:
            continue
        slot = next(
            (i for i, (left, right) in enumerate(PARTY_COLUMNS, 1) if left < hit.x < right),
            None,
        )
        if slot is not None:
            slots.setdefault(slot, set()).add(name)
    return slots


def party_names(hits):
    slots = party_name_slots(hits)
    if not slots or any(len(names) != 1 for names in slots.values()):
        raise TaskError("combat_party_unreadable", "无法准确读取当前编队名称，未启动自动排轴")
    if sorted(slots) != list(range(1, len(slots) + 1)):
        raise TaskError("combat_party_unreadable", "编队位置读取不完整，未启动自动排轴")
    return tuple(next(iter(slots[index])) for index in sorted(slots))
