"""System tray icon for tapeback — pure-Python SNI implementation."""

import asyncio
import logging
import os
import threading
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path

from dbus_next import BusType, Message, MessageType
from dbus_next.aio import MessageBus

from tapeback import _tray_icons, const
from tapeback._dbusmenu import MENU_OBJECT_PATH, DBusMenu, MenuItem
from tapeback._sni import SNI_OBJECT_PATH, StatusNotifierItem, register_with_watcher
from tapeback._tray_env import TrayEnv, detect_tray_env
from tapeback._watchdog import RecordingWatchdog
from tapeback.pipeline import process_file, stop_and_process
from tapeback.recorder import Recorder, detect_devices, session_dir
from tapeback.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class TrayState(Enum):
    IDLE = auto()
    RECORDING = auto()
    PROCESSING = auto()


# tapeback-specific icon names: resolved as real PNGs under our own
# IconThemePath (see _tray_icons.write_icon_theme), not the system theme.
_STATE_ICONS: dict[TrayState, str] = {
    TrayState.IDLE: "tapeback-idle",
    TrayState.RECORDING: "tapeback-recording",
    TrayState.PROCESSING: "tapeback-processing",
}

# Real bitmaps alongside the themed names: COSMIC's applet renders only pixmaps.
_STATE_PIXMAPS = {
    TrayState.IDLE: [_tray_icons.IDLE_PIXMAP],
    TrayState.RECORDING: [_tray_icons.RECORDING_PIXMAP],
    TrayState.PROCESSING: [_tray_icons.PROCESSING_PIXMAP],
}


def _icon_theme_dir() -> Path:
    """Install the PNG icons once per run and return their IconThemePath dir.

    Icons go both into an IconThemePath directory and into the user's hicolor
    theme — applets resolve IconName through either one or the other.
    """
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    _tray_icons.install_hicolor_icons(base)
    return _tray_icons.write_icon_theme(base / "tapeback" / "icons")


# Stable menu IDs referenced by DBusMenu.Event handler.
_ID_START = 1
_ID_STOP = 2
_ID_PROCESSING = 3
_ID_SEP = 4
_ID_STATUS = 5
_ID_QUIT = 6
_ID_RERUN = 7


def build_menu_items(
    state: TrayState,
    on_start: Callable[[], None] | None = None,
    on_stop: Callable[[], None] | None = None,
    on_status: Callable[[], None] | None = None,
    on_quit: Callable[[], None] | None = None,
    on_rerun: Callable[[], None] | None = None,
) -> list[MenuItem]:
    """Pure layout for current state — extracted so it can be unit-tested."""
    return [
        MenuItem(
            id=_ID_START,
            label="Start Recording",
            visible=(state == TrayState.IDLE),
            on_clicked=on_start,
        ),
        MenuItem(
            id=_ID_STOP,
            label="Stop Recording",
            visible=(state == TrayState.RECORDING),
            on_clicked=on_stop,
        ),
        MenuItem(
            id=_ID_PROCESSING,
            label="Processing...",
            enabled=False,
            visible=(state == TrayState.PROCESSING),
        ),
        MenuItem(id=_ID_SEP, type="separator"),
        MenuItem(
            id=_ID_RERUN,
            label="Re-run Last Transcript",
            enabled=(state == TrayState.IDLE),
            on_clicked=on_rerun,
        ),
        MenuItem(id=_ID_STATUS, label="Status", on_clicked=on_status),
        MenuItem(id=_ID_QUIT, label="Quit", on_clicked=on_quit),
    ]


class TrayApp:
    """SNI-driven tray app — replaces the old pystray implementation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._recorder = Recorder()
        self._state = TrayState.IDLE
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopped: asyncio.Event | None = None
        self._sni: StatusNotifierItem | None = None
        self._menu: DBusMenu | None = None
        self._bus: MessageBus | None = None
        self._watchdog: RecordingWatchdog | None = None
        self._notification_tasks: set[asyncio.Task[None]] = set()

    def run(self) -> None:
        """Blocking entry point — runs the asyncio loop until Quit fires."""
        asyncio.run(self._run_async())

    async def _run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stopped = asyncio.Event()

        if self._recorder.is_recording():
            self._state = TrayState.RECORDING

        self._menu = DBusMenu(self._current_menu_items())
        self._sni = StatusNotifierItem(
            app_id="tapeback",
            title="tapeback",
            menu_path=MENU_OBJECT_PATH,
        )
        self._sni.set_icon_theme_path(str(_icon_theme_dir()))
        self._sni.set_icon(_STATE_ICONS[self._state], _STATE_PIXMAPS[self._state])
        self._sni.set_tooltip("tapeback", self._tooltip_text())
        self._sni.set_callbacks(on_activate=self._on_activate)

        self._bus = await MessageBus(bus_type=BusType.SESSION).connect()
        self._bus.export(SNI_OBJECT_PATH, self._sni)
        self._bus.export(MENU_OBJECT_PATH, self._menu)

        unique_name = self._bus.unique_name
        if unique_name is None:
            # connect() should always populate this; if it didn't, we have no
            # name to register and the tray is unreachable anyway.
            raise RuntimeError("D-Bus connect returned without a unique name")
        # Full "bus-name/object-path" form: some watchers (COSMIC's applet) do not
        # resolve a bare bus name to the default SNI path, and the icon never renders.
        item_name = f"{unique_name}{SNI_OBJECT_PATH}"
        if not await _register_with_retry(self._bus, item_name, self._stopped):
            logger.warning(
                "Tray will not appear. On GNOME install "
                "gnome-shell-extension-appindicator and re-login."
            )

        await self._stopped.wait()
        self._bus.disconnect()

    # --- menu / state ---------------------------------------------------------

    def _current_menu_items(self) -> list[MenuItem]:
        return build_menu_items(
            self._state,
            on_start=self._on_start,
            on_stop=self._on_stop,
            on_status=self._on_status,
            on_quit=self._on_quit,
            on_rerun=self._on_rerun,
        )

    def _tooltip_text(self) -> str:
        if self._state == TrayState.RECORDING:
            session = self._recorder.get_session_info()
            name = session["session_name"] if session else "unknown"
            return f"Recording ({name})"
        if self._state == TrayState.PROCESSING:
            return "Processing..."
        return "Idle"

    def _update_state(self, new_state: TrayState) -> None:
        """Called from the loop thread — updates SNI + menu in place."""
        self._state = new_state
        if self._sni is not None:
            self._sni.set_icon(_STATE_ICONS[new_state], _STATE_PIXMAPS[new_state])
            self._sni.set_tooltip("tapeback", self._tooltip_text())
        if self._menu is not None:
            self._menu.replace_items(self._current_menu_items())

    def _update_state_threadsafe(self, new_state: TrayState) -> None:
        """Schedule a state update from a worker thread."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._update_state, new_state)

    # --- menu callbacks (fire on asyncio loop thread) ------------------------

    def _on_activate(self) -> None:
        """Left-click on icon: shortcut for start/stop depending on state."""
        with self._lock:
            current = self._state
        if current == TrayState.IDLE:
            self._on_start()
        elif current == TrayState.RECORDING:
            self._on_stop()

    def _on_start(self) -> None:
        with self._lock:
            if self._state != TrayState.IDLE:
                return
            self._update_state(TrayState.RECORDING)
        threading.Thread(target=self._do_start, daemon=True).start()

    def _do_start(self) -> None:
        try:
            detect_devices(self._settings)
            session_name = self._recorder.start(self._settings)
            logger.info("Recording started: %s", session_name)
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._start_watchdog, session_name)
        except Exception:
            logger.exception("Failed to start recording")
            self._update_state_threadsafe(TrayState.IDLE)

    def _start_watchdog(self, session_name: str) -> None:
        if self._state != TrayState.RECORDING:
            return
        if not (self._settings.auto_stop_hours or self._settings.auto_stop_silence_minutes):
            return
        path = session_dir(self._settings, session_name)

        def auto_stop(message: str) -> None:
            logger.info("%s", message)
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._on_auto_stop, watchdog, session_name)

        watchdog = RecordingWatchdog(
            path / const.FILE_MONITOR,
            path / const.FILE_MIC,
            self._settings,
            on_status=auto_stop,
        )
        self._watchdog = watchdog
        watchdog.start()

    def _on_auto_stop(self, watchdog: RecordingWatchdog, session_name: str) -> None:
        if self._watchdog is not watchdog:
            return
        session = self._recorder.get_session_info()
        if session and session["session_name"] == session_name:
            self._on_stop()
        else:
            self._close_watchdog()
            self._update_state(TrayState.IDLE)

    def _close_watchdog(self) -> None:
        if self._watchdog is not None:
            self._watchdog.close()
            self._watchdog = None

    def _on_stop(self) -> None:
        with self._lock:
            if self._state != TrayState.RECORDING:
                return
            self._close_watchdog()
            self._update_state(TrayState.PROCESSING)
        threading.Thread(target=self._do_stop_and_process, daemon=True).start()

    def _do_stop_and_process(self) -> None:
        try:
            md_path = stop_and_process(
                self._recorder,
                self._settings,
                on_status=lambda msg: logger.info(msg),
            )
            logger.info("Saved: %s", md_path)
        except Exception:
            logger.exception("Processing failed")
        finally:
            self._update_state_threadsafe(TrayState.IDLE)

    def _on_rerun(self) -> None:
        with self._lock:
            if self._state != TrayState.IDLE or self._recorder.is_recording():
                return
            self._update_state(TrayState.PROCESSING)
        threading.Thread(target=self._do_rerun, daemon=True).start()

    def _do_rerun(self) -> None:
        try:
            directory = self._settings.vault_path / self._settings.attachments_dir
            audio = max(
                (path for path in directory.glob("*.wav") if path.is_file()),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
                default=None,
            )
            if audio is None:
                status = "No saved recording found."
            else:
                note = process_file(
                    audio, self._settings, do_summarize=False, on_status=logger.info
                )
                status = f"Transcript saved: {note.name}"
        except Exception:
            logger.exception("Could not rerun the last transcript")
            status = "Transcription failed. See the TapeBack logs for details."
        finally:
            self._update_state_threadsafe(TrayState.IDLE)
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._notify, status)

    def _on_status(self) -> None:
        session = self._recorder.get_session_info()
        if session:
            status = f"Recording: {session['session_name']} (started {session['started_at']})"
        elif self._state == TrayState.PROCESSING:
            status = "Processing transcript…"
        else:
            status = "Idle — ready to record"
        self._notify(status)

    def _notify(self, status: str) -> None:
        logger.info("%s", status)
        if self._bus is not None:
            task = asyncio.create_task(self._send_notification(status))
            self._notification_tasks.add(task)
            task.add_done_callback(self._notification_tasks.discard)

    async def _send_notification(self, status: str) -> None:
        if self._bus is None:
            return
        try:
            reply = await self._bus.call(
                Message(
                    destination="org.freedesktop.Notifications",
                    path="/org/freedesktop/Notifications",
                    interface="org.freedesktop.Notifications",
                    member="Notify",
                    signature="susssasa{sv}i",
                    body=["TapeBack", 0, "tapeback", "TapeBack", status, [], {}, -1],
                )
            )
            if reply is not None and reply.message_type == MessageType.ERROR:
                logger.warning("Desktop notification failed: %s", reply.error_name)
        except OSError:
            logger.exception("Could not send desktop notification")

    def _on_quit(self) -> None:
        with self._lock:
            self._close_watchdog()
            if self._state == TrayState.RECORDING:
                try:
                    monitor_path, _ = self._recorder.stop()
                    logger.info(
                        "Recording stopped on quit, files preserved in %s/",
                        monitor_path.parent,
                    )
                except Exception:
                    logger.exception("Error stopping recording on quit")
        if self._stopped is not None and self._loop is not None:
            self._loop.call_soon_threadsafe(self._stopped.set)


# Autostart runs before the desktop's panel applet claims the watcher name, so a
# single registration attempt loses the race and the tray idles invisibly for the
# whole session. ~2 minutes of retries covers a slow login; the delay doubles as
# the wait between attempts.
_REGISTER_ATTEMPTS = 24
_REGISTER_RETRY_DELAY_S = 5.0


async def _register_with_retry(
    bus: MessageBus,
    item_name: str,
    stopped: asyncio.Event,
    *,
    attempts: int = _REGISTER_ATTEMPTS,
    delay: float = _REGISTER_RETRY_DELAY_S,
) -> bool:
    """Register the SNI with the watcher, retrying while the desktop starts up.

    Returns False once attempts are exhausted or `stopped` fires, so the tray can
    still be quit while the watcher never appears.
    """
    for attempt in range(attempts):
        try:
            await register_with_watcher(bus, item_name)
            logger.info("Tray registered with StatusNotifierWatcher")
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt == attempts - 1:
                logger.exception("Failed to register with StatusNotifierWatcher")
            else:
                logger.warning(
                    "StatusNotifierWatcher not ready (%s); retrying in %.0fs",
                    exc,
                    delay,
                )
            try:
                await asyncio.wait_for(stopped.wait(), delay)
                return False
            except TimeoutError:
                continue
    return False


def _warn_if_tray_host_missing(env: TrayEnv) -> None:
    """Emit the AppIndicator hint exactly once via the logger.

    Extracted so that v0.9.5 doesn't double-print like v0.9.4 did (both
    `print(...)` and `logger.warning(...)` ended up in user logs).
    """
    if env.needs_appindicator_hint:
        logger.warning("%s", env.hint_message)


def run_tray() -> None:
    """Entry point for the `tapeback tray` command."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = get_settings()
    _warn_if_tray_host_missing(detect_tray_env())
    TrayApp(settings).run()
