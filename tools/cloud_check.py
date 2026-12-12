"""Exercise the installed plugin's browser path using only an offline test page."""

import asyncio
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, patch


async def check_cloud(task):
    from ok.device.capture_methods.browser import BrowserCaptureMethod
    from ok.device.interaction_methods.browser import BrowserInteraction
    from playwright.async_api import async_playwright

    root = type(task).__module__.rsplit(".", 1)[0]
    session = import_module(".patrol.cloud", root).CloudSession
    native = import_module(".patrol.native", root)
    options = import_module(".patrol.options", root)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="msedge", headless=True)
        try:
            context = await browser.new_context(viewport={"width": 1920, "height": 1080}, offline=True)
            page = await context.new_page()
            await page.set_content("""
            <style>body{margin:0}</style>
            <div id="gameVideo"><canvas id="gamePlayLayer" width="1920" height="1080"></canvas></div>
            <script>window.events=[];
            for(const name of ['keydown','keyup','mousedown','mouseup','mousemove','wheel']) {
                window.addEventListener(name,e=>events.push([name,e.key,e.clientX,e.clientY,e.movementX,e.movementY]));
            }</script>""")
            # Simulate only the URL. Rendering, input and event handling are real Playwright.
            surface = SimpleNamespace(
                url="https://yh.wanmei.com/cloud/",
                is_closed=page.is_closed,
                evaluate=page.evaluate,
                keyboard=page.keyboard,
                mouse=page.mouse,
            )
            capture = SimpleNamespace(page=surface, loop=asyncio.get_running_loop())
            capture.run_in_loop = lambda coro: BrowserCaptureMethod.run_in_loop(capture, coro)
            channel = BrowserInteraction(capture)
            executor = task.executor

            async def exercise(game):
                with game.input.active():
                    await game.frame(fresh=True)
                    await game.input.hold("Escape", 0.035)
                    await game.tap(0.5, 0.5, settle=0)
                    await game.drag((0.2, 0.2), (0.7, 0.8), settle=0)
                    await game.input.move_relative(-63, 8)
                    await game.input.key_down("w")
                    capture.page = None
                    try:
                        game.input.check()
                    except native.Stopped:
                        assert not game.input.held
                    else:
                        raise AssertionError("lost page was not detected")

            def worker():
                with (
                    patch.object(task, "is_browser", return_value=True),
                    patch.object(task, "is_foreground", side_effect=AssertionError("native focus check")),
                    patch.object(task, "bring_to_front", side_effect=AssertionError("native focus")),
                    patch.object(executor.device_manager, "interaction", channel),
                ):
                    task.config["运行到"] = options.PREFLIGHT
                    task._enabled = True
                    try:
                        assert task.run()
                        assert "自检通过" in task.info["本轮结果"]
                        game = native.NativeGame(
                            task, options.Options.parse(task.config), Mock(), cloud=session(channel)
                        )
                        asyncio.run(exercise(game))
                    finally:
                        task._enabled = False
                        task.config["运行到"] = options.FULL

            executor.onetime_tasks.remove(task)
            try:
                await asyncio.to_thread(worker)
            finally:
                executor.onetime_tasks.append(task)
            events = await page.evaluate("window.events")
            keys = [(row[0], row[1]) for row in events if row[0].startswith("key")]
            assert keys == [("keydown", "Escape"), ("keyup", "Escape"), ("keydown", "w"), ("keyup", "w")], (
                keys
            )
            assert [r[2:4] for r in events if r[0] == "mousedown"] == [[960, 540], [384, 216]]
            assert [r[2:4] for r in events if r[0] == "mouseup"][-1] == [1344, 864]
            assert any(r[4:] == [-63, 8] for r in events)
            print("BROWSER PASS", "offline Edge, host input, OCR, drag, relative camera, lost-page release")
        finally:
            await browser.close()
