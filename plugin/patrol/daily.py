"""Optional integration with the in-memory daily task list of OK-NTE 1.5.20.

The host initializes and normalizes its fixed list before importing plugins.
Persist our row separately, including its order, without changing host source files.
"""

from copy import deepcopy
from importlib import import_module

ROW = "nte_police_patrol"
_BINDING = "_nte_police_patrol_binding"


class Registration:
    def __init__(self, module, routine, task):
        from ok.util.config import Config

        self.module = module
        self.routine = routine
        self.tasks = [task]
        self.entry = module.DailyRoutineEntry(ROW, type(task), enabled_by_default=False)
        self.store = Config("PolicePatrolDaily", {"row": {}, "settings": {}})
        self.listeners = []
        self.items_key = routine.CONF_ITEMS
        self.items = routine.config
        self.settings = routine.routine_task_configs
        existing = self.items.get(self.items_key, [])
        saved = self.store.get("row", {})
        settings = self.store.get("settings", {})
        if not isinstance(existing, list) or not all(isinstance(item, dict) for item in existing):
            raise ValueError("日常任务列表格式不兼容")
        if any(e.task_id == ROW for e in module.DAILY_ROUTINE_ENTRIES):
            raise ValueError("已存在同名日常任务")
        if not all(
            isinstance(c, dict) and callable(getattr(c, "save_file", None))
            for c in (self.items, self.settings)
        ):
            raise ValueError("日常任务配置接口不兼容")
        module.DAILY_ROUTINE_ENTRIES = (*module.DAILY_ROUTINE_ENTRIES, self.entry)
        try:
            # Only hydrate this entry in memory. Ordinary edits go through the host Config APIs.
            items = [it for it in existing if it.get("id") != ROW]
            position = saved.get("index", len(items))
            if type(position) is not int or position < 0:
                position = len(items)
            items.insert(position, {"id": ROW, "enabled": saved.get("enabled") is True})
            dict.__setitem__(self.items, self.items_key, items)
            dict.__setitem__(self.settings, ROW, deepcopy(settings))
            self._observe(self.items, self._save_row)
            self._observe(self.settings, self._save_settings)
            setattr(routine, _BINDING, self)
        except Exception:
            self.close()
            raise

    def _observe(self, config, save_own):
        # Instance scoped: leave other Config objects and other tasks untouched.
        previous = config.save_file

        def save():
            previous()
            save_own()

        config.save_file = save
        self.listeners.append((config, previous, save))

    def _save_row(self):
        for index, item in enumerate(self.items.get(self.items_key, [])):
            if isinstance(item, dict) and item.get("id") == ROW:
                self.store["row"] = {"enabled": item.get("enabled") is True, "index": index}
                return

    def _save_settings(self):
        if ROW in self.settings:
            self.store["settings"] = deepcopy(self.settings[ROW])

    def detach(self, task):
        self.tasks = [t for t in self.tasks if t is not task]
        if not self.tasks:
            self.close()

    def close(self):
        for config, previous, save in self.listeners:
            if config.save_file is save:
                config.save_file = previous
        self.listeners.clear()
        self.module.DAILY_ROUTINE_ENTRIES = tuple(
            e for e in self.module.DAILY_ROUTINE_ENTRIES if e is not self.entry
        )
        items = self.items.get(self.items_key, [])
        dict.__setitem__(self.items, self.items_key, [it for it in items if it.get("id") != ROW])
        dict.pop(self.settings, ROW, None)
        if getattr(self.routine, _BINDING, None) is self:
            delattr(self.routine, _BINDING)


def register(task):
    module = import_module("src.tasks.daily.DailyRoutineTask")
    routine = task.get_task_by_class(module.DailyRoutineTask)
    if routine is None or not isinstance(module.DAILY_ROUTINE_ENTRIES, tuple):
        return None
    existing = getattr(routine, _BINDING, None)
    if existing is not None:
        # During a hot reload the old task and candidate briefly coexist. The
        # executor resolves their class by module/qualname, independent of object id.
        existing.tasks.append(task)
        return existing
    return Registration(module, routine, task)
