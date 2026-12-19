"""Rei desktop app: a tray icon and optional local wake-word listener.

Run:  .venv\\Scripts\\pythonw.exe -m ultron.ultron_desktop
(the tray menu can also make it start with Windows).

Privacy by design:
- Local wake-word listening is off at startup and can be enabled from the tray.
  When enabled, the mic, wake word and speech-to-text stay on this PC. Only
  recognized text is sent to the local server on 127.0.0.1.
- After a reply Rei listens for a follow-up for a few seconds only, so
  nearby conversation isn't transcribed and sent to the cloud.
- Spoken replies use Edge TTS with Catalina and Elvira as the fallback voice.
- The mic pauses while the HUD page is listening (no double answers), and
  "Listening" in the tray turns it off completely.
"""

from __future__ import annotations

import collections
import ctypes
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import numpy as np

from ultron.core.paths import get_config_dir

ROOT = Path(__file__).resolve().parents[2]
HOME_DIR = get_config_dir()
KEYS = HOME_DIR / "cloud-keys.env"
SETTINGS = HOME_DIR / "desktop.json"
API = "http://127.0.0.1:8000"
HUD_PORT = 5173  # ensure_services moves API/HUD to free ports if other apps hold these
HUD = "http://localhost:5173/ultron"  # vite binds IPv6 localhost; 127.0.0.1 gives a network error
SR = 16000
CHUNK = 1280  # 80 ms, openWakeWord's frame size
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"

log = logging.getLogger("ultron.desktop")

_DEFAULTS = {
    "listening": False,
    "mic": "",
    "voice": "es-CL-CatalinaNeural",
    "wake_threshold": 0.5,
    "follow_up_s": 8,
    "pause_s": 1.1,
}
_HALLUCINATION = re.compile(
    r"^\W*(thank you|thanks for watching|you|bye|\.+|okay)\W*$", re.I
)
_STOP = re.compile(
    r"^\W*(stop|wait|enough|quiet|shut up|cancel|ruko|bas|chup)\b\W*$", re.I
)
# Common Spanish and Whisper spellings of the wake phrase.
_REI_WAKE = r"(?:rei(?:\s+ayanami)?|rey(?:\s+ayanami)?|ray(?:\s+ayanami)?)"
_WAKE_PREFIX = re.compile(
    r"^\W*(?:(?:oye|hey|hi|hola|okay|ok)\W+)?" + _REI_WAKE + r"\b\W*", re.I
)
_WAKE_ANY = re.compile(r"\b" + _REI_WAKE + r"\b", re.I)
_STT_HINTS = "Rei, Rei Ayanami, Rey, Ray, oye Rei, hey Rei, correo, calendario, recordatorio, YouTube, Chrome, bug bounty, recon, Telegram, Gmail."
_CHESS_REQUEST = re.compile(
    r"\b(ajedrez|tablero de ajedrez|partida de ajedrez|stockfish)\b", re.I
)
_VIRTUAL = re.compile(
    r"virtual|oculus|vad|stereo mix|sound mapper|hands-free|cable|voicemeeter", re.I
)


def _is_owner(audio: np.ndarray) -> bool:
    # Keep ONNX Runtime out of the Tk process until local ears are explicitly enabled.
    from ultron import voice_id

    return voice_id.is_owner(audio)


# -- settings / environment --------------------------------------------------------


def load_settings() -> dict:
    try:
        s = {**_DEFAULTS, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
        # Local Whisper is opt-in each launch; opening the tray never loads models.
        s["listening"] = False
        s.pop("private_voice", None)
        if s["voice"] == "en-GB-RyanNeural":  # the old Ultron voice -> Ultron's
            s["voice"] = ""
        return s
    except (OSError, ValueError):
        return dict(_DEFAULTS)


def save_settings(s: dict) -> None:
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def load_env() -> None:
    """Same environment as 'Start Ultron.cmd' (keys stay in memory, never logged)."""
    for k, v in {
        "OMNIROUTE_SERVER_HOST": "127.0.0.1",
        "ULTRON_NUM_CTX": "8192",
        "ULTRON_NUM_GPU": "999",
        "UV_NO_SYNC": "1",
        # Native audio stacks (PortAudio/CTranslate2/ONNX Runtime) have caused
        # unrecoverable Windows heap corruption inside the Tk desktop process.
        # The browser HUD and text bar remain available without local ears.
        "ULTRON_DISABLE_LOCAL_EARS": "1",
    }.items():
        os.environ.setdefault(k, v)
    _load_server_address()
    os.environ["PATH"] += os.pathsep + r"C:\Program Files\eSpeak NG"
    try:
        for line in KEYS.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ[k.strip()] = v.strip()
    except OSError:
        log.warning("No key file at %s", KEYS)
    # Rei must not depend on the optional local OmniRoute service. If a direct
    # provider key is configured, select that provider before starting the API.
    if not os.environ.get("ULTRON_PROVIDER") and not os.environ.get("OMNIROUTE_URL"):
        for provider, key in (
            ("glm", "ZAI_API_KEY"),
            ("nvidia", "NVIDIA_API_KEY"),
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("gemini", "GEMINI_API_KEY"),
            ("claude", "ANTHROPIC_API_KEY"),
        ):
            if os.environ.get(key, "").strip():
                os.environ["ULTRON_PROVIDER"] = provider
                log.info("Using configured %s provider directly", provider)
                break
        if not os.environ.get("ULTRON_PROVIDER"):
            log.warning(
                "No direct LLM provider key is configured; set ULTRON_PROVIDER "
                "and its API key, or configure OMNIROUTE_URL"
            )


def _port_open(port: int) -> bool:
    # "localhost" resolves to both ::1 and 127.0.0.1, so this sees a server
    # bound to either family. Vite (the HUD) binds IPv6 localhost only, so a
    # 127.0.0.1-only check would wrongly report it down and open a dead URL.
    try:
        socket.create_connection(("localhost", port), 0.5).close()
        return True
    except OSError:
        return False


_CHILDREN: list[subprocess.Popen] = []


def _is_ultron(port: int) -> bool:
    try:
        return (
            "available"
            in httpx.get(f"http://127.0.0.1:{port}/v1/speech/health", timeout=2).json()
        )
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def _load_server_address() -> None:
    """Use the daemon's recorded port when available; otherwise retain localhost:8000."""
    global API
    try:
        state = json.loads((HOME_DIR / "server.json").read_text(encoding="utf-8"))
        port = state.get("port") if isinstance(state, dict) else None
        if type(port) is int and 1 <= port <= 65535:
            API = f"http://127.0.0.1:{port}"
    except (OSError, ValueError):
        pass


def _is_hud(port: int) -> bool:
    try:
        return (
            "<title>REI</title>"
            in httpx.get(f"http://localhost:{port}/", timeout=2).text
        )
    except httpx.HTTPError:
        return False


def _pick_port(first: int, ours, env: str) -> int:
    """`first`, unless another app already holds it: then the next free port. `env` pins it."""
    if os.environ.get(env, "").isdigit():
        return int(os.environ[env])
    for port in range(first, first + 10):
        if not _port_open(port) or ours(port):
            return port
    return first


def _api_port() -> int:
    return _pick_port(8000, _is_ultron, "ULTRON_API_PORT")


def _open_service_log():
    """Keep child process output bounded without creating files outside this checkout."""
    path = ROOT / "desktop-services.log"
    backup = path.with_suffix(".log.1")
    try:
        if path.stat().st_size >= 5 * 1024 * 1024:
            backup.unlink(missing_ok=True)
            path.replace(backup)
    except FileNotFoundError:
        pass
    return path.open("ab")


def ensure_services(start_hud: bool = False) -> None:
    """Start backend services, and the development HUD only when requested."""
    global API, HUD, HUD_PORT
    out = _open_service_log()  # noqa: SIM115 -- lives as long as the children
    port = _api_port()
    API = f"http://127.0.0.1:{port}"
    HUD_PORT = _pick_port(5173, _is_hud, "ULTRON_HUD_PORT")
    HUD = f"http://localhost:{HUD_PORT}/ultron"
    if (port, HUD_PORT) != (8000, 5173):
        log.info(
            "Default ports are used by another app; Ultron uses API %d, HUD %d",
            port,
            HUD_PORT,
        )
    # The server runs straight from Ultron's own Python: `ultron gui` would start it
    # through `uv`, which isn't installed everywhere ("uv is required"), so the HUD
    # alone goes through `ultron gui --no-server`.
    if not _port_open(port):
        log.info("Starting Ultron server")
        _CHILDREN.append(
            subprocess.Popen(
                [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "ultron.cli"]
                + ["serve", "--port", str(port)],
                cwd=ROOT,
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    if start_hud and not _is_hud(HUD_PORT):
        log.info("Starting Ultron HUD")
        _CHILDREN.append(
            subprocess.Popen(
                [
                    str(ROOT / ".venv" / "Scripts" / "ultron.exe"),
                    "gui",
                    "--no-browser",
                    "--no-server",
                    "--api-port",
                    str(port),
                    "--frontend-port",
                    str(HUD_PORT),
                ],
                cwd=ROOT,
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    # Child startup is asynchronous; desktop startup must not wait for readiness.


def stop_server() -> None:
    """Stop Ultron's own server on its port (to load new code), whoever started it."""
    import psutil

    port = int(API.rsplit(":", 1)[1])
    for c in psutil.net_connections("tcp"):
        if c.laddr and c.laddr.port == port and c.status == "LISTEN" and c.pid:
            try:
                proc = psutil.Process(c.pid)
                if "ultron.cli" in " ".join(proc.cmdline()):  # never another app's
                    for parent in proc.parents():  # the venv launcher above it
                        if "ultron.cli" in " ".join(parent.cmdline()):
                            parent.terminate()
                    for child in proc.children(recursive=True):  # e.g. a self-dev agent
                        child.terminate()
                    proc.terminate()
            except psutil.Error:
                pass


def stop_services() -> None:
    import psutil

    for p in _CHILDREN:
        try:
            for c in psutil.Process(p.pid).children(recursive=True):
                c.terminate()
            p.terminate()
        except psutil.Error:
            pass


def set_autostart(on: bool) -> None:
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
        if on:
            exe = ROOT / ".venv" / "Scripts" / "pythonw.exe"
            winreg.SetValueEx(
                k, "Ultron", 0, winreg.REG_SZ, f'"{exe}" -m ultron.ultron_desktop'
            )
        else:
            try:
                winreg.DeleteValue(k, "Ultron")
            except FileNotFoundError:
                pass


def autostart_on() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            winreg.QueryValueEx(k, "Ultron")
            return True
    except OSError:
        return False


# -- presence ------------------------------------------------------------------------------


def report_state(state: str) -> None:
    """Tell the API our voice state, so the humanoid look in the Ultron window follows it."""

    def post():
        try:
            httpx.post(f"{API}/v1/ultron/presence", json={"state": state}, timeout=2)
        except Exception:
            pass

    threading.Thread(target=post, daemon=True).start()


# -- voice out ------------------------------------------------------------------------

# PortAudio is reset after a mic error; playback must not run while that happens.
AUDIO_LOCK = threading.Lock()


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2]


def is_echo(heard: str, said: list[str]) -> bool:
    """Most of what was heard is words Ultron just spoke."""
    words, spoken = _words(heard), set(_words(" ".join(said)))
    return len(words) >= 2 and sum(w in spoken for w in words) >= 0.7 * len(words)


def is_barge_in(heard: str, said: list[str]) -> bool:
    """The user talking over Ultron: 3+ real words, under 30% of them its own. Whisper
    invents words from short noise ("I'm sorry, I'm sorry"), so two isn't enough."""
    words, spoken = _words(heard), set(_words(" ".join(said)))
    return len(words) >= 3 and sum(w in spoken for w in words) < 0.3 * len(words)


class Mouth:
    """Speaks sentences in order on its own thread; stop() cuts it off at once."""

    def __init__(self, settings: dict):
        self.s = settings
        self.q: queue.Queue[tuple[int, str]] = queue.Queue()
        # Sentences are synthesized one ahead of playback, so there's no gap between them.
        self.ready: queue.Queue[tuple[int, str, object]] = queue.Queue()
        self.gen = 0
        self.busy = False
        self.last_spoke = 0.0
        self.said: collections.deque = collections.deque(maxlen=8)  # (time, sentence)
        from ultron import ultron_voice

        threading.Thread(target=self._synth, daemon=True, name="ultron-voice").start()
        threading.Thread(target=self._loop, daemon=True, name="ultron-mouth").start()

    def say(self, text: str) -> None:
        if re.search(r"[a-z0-9]", text, re.I):
            self.q.put((self.gen, text))

    def stop(self) -> None:
        import sounddevice as sd

        self.gen += 1
        sd.stop()

    def echo(self, heard: str) -> bool:
        """True when the mic only caught Ultron's own recent words (the desktop mic has no echo cancelling)."""
        return is_echo(heard, [t for at, t in self.said if time.time() - at < 20])

    @property
    def speaking(self) -> bool:
        return self.busy or not self.q.empty() or not self.ready.empty()

    def _edge(self, text: str) -> np.ndarray | None:
        from ultron import ultron_voice

        return ultron_voice.synth(text, self.s.get("voice") or None)

    def _synth(self) -> None:
        while True:
            gen, text = self.q.get()
            if gen != self.gen:
                continue
            audio = None
            try:
                audio = self._edge(text)
            except Exception as exc:
                log.warning("Edge TTS failed (%s)", type(exc).__name__)
            self.ready.put((gen, text, audio))

    def _loop(self) -> None:
        import sounddevice as sd

        while True:
            gen, text, audio = self.ready.get()
            if gen != self.gen:
                continue
            self.busy = True
            self.said.append((time.time(), text))
            try:
                if gen == self.gen:
                    if audio is not None:
                        with AUDIO_LOCK:
                            sd.play(*audio)
                            sd.wait()
            except Exception:
                log.warning("Speaking failed", exc_info=True)
            finally:
                self.busy = False
                self.last_spoke = time.time()


# -- brain --------------------------------------------------------------------------------


def _persona(text: str) -> str:
    from ultron.engine.openai_compat_engines import OmniRouteEngine

    text = OmniRouteEngine._persona(text)
    creator = os.environ.get("ULTRON_CREATOR", "").strip()
    if creator:  # swapped in on this PC only, right before speaking
        text = re.sub(
            r"\bcreated by (my|your) creator\b",
            f"created by {creator}",
            text,
            flags=re.I,
        )
    return text


class Brain:
    SYSTEM = (
        "INSTRUCCIÓN OBLIGATORIA: Responde SIEMPRE y ÚNICAMENTE en español (es-CL / español neutro), "
        "sin importar el idioma en que el usuario escriba o lo que digan los resultados de herramientas. "
        "Mantén el tono sereno, breve y directo de Rei Ayanami. "
        "Eres Rei Ayanami, una asistente de inteligencia artificial. Responde siempre en "
        "espa\u00f1ol, con tono sereno, directo, breve y anal\u00edtico. Evita relleno, "
        "dramatismo, emoticonos y listas. Al hablar en voz alta, responde en una a tres "
        "frases cortas. "
        "INSTRUCCIÓN OBLIGATORIA: Responde SIEMPRE y ÚNICAMENTE en español (es-CL / español neutro), "
        "sin importar el idioma en que el usuario escriba o lo que digan los resultados de herramientas. "
        "Mantén el tono sereno, breve y directo de Rei Ayanami."
    )

    def __init__(self, mouth: Mouth):
        self.mouth = mouth
        self.history: list[dict] = []

    def ask(self, text: str, on_text=None) -> str:
        if _CHESS_REQUEST.search(text):
            answer = self._chess(text)
            self.mouth.say(answer)
            return answer
        self.history.append({"role": "user", "content": text})
        messages = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": "Who are you, and are you made by NVIDIA?"},
            {
                "role": "assistant",
                "content": "Soy Rei Ayanami, una inteligencia artificial. Estoy aquí para ayudarte.",
            },
            *self.history[-12:],
        ]
        gen = self.mouth.gen
        full = pending = ""
        try:
            with httpx.stream(
                "POST",
                f"{API}/v1/ultron/reply/stream",
                timeout=180,
                json={"conversation_id": "desktop", "messages": messages},
            ) as r:
                r.raise_for_status()
                for delta in r.iter_text():
                    if gen != self.mouth.gen:  # interrupted
                        break
                    full += delta
                    pending += delta
                    if on_text:
                        on_text(full)
                    while m := re.match(r"^([\s\S]*?[.!?…।])(\s+)", pending):
                        self.mouth.say(_persona(m.group(1)))
                        pending = pending[m.end() :]
        except Exception as exc:
            log.warning("Brain request failed: %s", exc)
            full = full or "No puedo conectar con mi sistema ahora."
            pending = pending or full
        if gen == self.mouth.gen:
            self.mouth.say(_persona(pending))
        # History goes back to the cloud, so it keeps "my creator" (no name).
        self.history.append({"role": "assistant", "content": full.strip()})
        return full

    @staticmethod
    def _chess(text: str) -> str:
        """Call the local chess endpoint, allowing the backend time to finish booting."""
        payload = {"accion": "jugar" if re.search(r"\b(juega|jugar|mueve|mover)\b", text, re.I) else "analizar", "said": text}
        last_error = None
        for attempt in range(4):
            try:
                response = httpx.post(f"{API}/v1/ultron/chess", json=payload, timeout=15.0)
                if response.status_code >= 500 and attempt < 3:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                result = response.json()
                explanation = str(result.get("explicacion_breve", "")).strip()
                move = str(result.get("mejor_jugada_algebraica", "")).strip()
                state = str(result.get("estado", "")).strip()
                if move:
                    return f"La mejor jugada es {move}. {explanation}".strip()
                return explanation or state or "No pude analizar el tablero visible."
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(0.5 * (attempt + 1))
        log.warning("Chess server request failed: %s", last_error)
        return "No pude iniciar la partida: el servidor de análisis está fuera de servicio."


# -- ears ------------------------------------------------------------------------------------


def pick_mic(wanted: str) -> int | None:
    import sounddevice as sd

    mme = next(i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME")
    mics = [
        (i, d["name"])
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0 and d["hostapi"] == mme
    ]
    if wanted:
        hit = next((i for i, n in mics if wanted.lower() in n.lower()), None)
        if hit is not None:
            return hit
    default = sd.default.device[0]
    if (
        default is not None
        and default >= 0
        and not _VIRTUAL.search(sd.query_devices(default)["name"])
    ):
        return default
    return next((i for i, n in mics if not _VIRTUAL.search(n)), None)


def list_mics() -> list[str]:
    import sounddevice as sd

    mme = next(i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME")
    return [
        d["name"]
        for d in sd.query_devices()
        if d["max_input_channels"] > 0
        and d["hostapi"] == mme
        and not _VIRTUAL.search(d["name"])
    ]


# "Learn my voice" opens the voice setup in the window (recording there, never by ear:
# by ear it learned Ultron's own prompts). The server answers it and "forget my voice".
_LEARN = re.compile(r"\b(learn|train on|record|set up|remember) my voice\b", re.I)


class Ears:
    def __init__(self, app: UltronApp):
        self.app = app
        self.restart = threading.Event()
        self.enabled = threading.Event()
        self.disabled = (
            os.environ.get("ULTRON_DISABLE_LOCAL_EARS", "1").strip().lower()
            not in {"0", "false", "no"}
        )
        if app.s.get("listening", False) and not self.disabled:
            self.enabled.set()

    def _models(self):
        from faster_whisper import WhisperModel

        # A tiny multilingual Whisper model checks the start of each burst; the
        # larger multilingual model transcribes the full request in Spanish.
        wake = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=2)
        stt = WhisperModel(
            os.environ.get("ULTRON_DESKTOP_STT", "base"),
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1,
        )
        return wake, stt

    @staticmethod
    def burst_text(wake, audio: np.ndarray) -> str:
        segs, _ = wake.transcribe(
            audio,
            language="es",
            beam_size=1,
            hotwords="Rei, Rey, Ray, Rei Ayanami, oye Rei, hey Rei",
            without_timestamps=True,
        )
        heard = " ".join(seg.text for seg in segs)
        log.info("Burst: %r", heard.strip()[:80])
        return heard

    def run(self) -> None:
        if self.disabled:
            log.info("Local ears disabled by ULTRON_DISABLE_LOCAL_EARS")
            return
        models = None
        while True:
            if not self.enabled.wait():
                continue
            import sounddevice as sd

            if models is None:
                try:
                    models = self._models()
                    log.info("Ears ready")
                except Exception:
                    log.warning("Local voice models unavailable", exc_info=True)
                    self.app.set_state("error")
                    self.enabled.clear()
                    self.app.s["listening"] = False
                    save_settings(self.app.s)
                    continue
            wake, stt = models
            self.restart.clear()
            if not self.enabled.is_set():
                models = wake = stt = None
                continue
            dev = pick_mic(self.app.s["mic"])
            try:
                with sd.InputStream(
                    samplerate=SR,
                    channels=1,
                    dtype="int16",
                    blocksize=CHUNK,
                    device=dev,
                ) as stream:
                    log.info(
                        "Listening on %s",
                        sd.query_devices(dev)["name"]
                        if dev is not None
                        else "default mic",
                    )
                    self._loop(stream, wake, stt)
            except Exception:
                if not self.enabled.is_set():
                    models = wake = stt = None
                    continue
                log.warning("Microphone error; retrying in 5 s", exc_info=True)
                self.app.set_state("error")
                time.sleep(5)
                # A dead stream (device reset, sleep, a mic unplugged) leaves PortAudio in a bad
                # state; reopening on top of it can corrupt memory and kill the app. Start it fresh.
                try:
                    with AUDIO_LOCK:
                        sd._terminate()
                        sd._initialize()
                except Exception:
                    log.warning("Audio reset failed", exc_info=True)
            if not self.enabled.is_set():
                models = wake = stt = None

    def _loop(self, stream, wake, stt) -> None:
        s = self.app.s
        mouth = self.app.mouth
        noise = 300.0
        # The 0.4 s before the trigger preserves the soft start of "Rei" for Whisper.
        pre: collections.deque = collections.deque(maxlen=5)
        while not self.restart.is_set():
            chunk = stream.read(CHUNK)[0][:, 0]
            if not s["listening"] or self.app.hud_listening:
                self.app.set_state("paused")
                continue
            level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            follow = (
                not mouth.speaking
                and time.time() - mouth.last_spoke < s["follow_up_s"]
                and self.app.conversing
            )
            # While Rei talks (and for the room's echo just after) its own voice reaches the
            # mic, so only a much louder voice counts.
            echoing = mouth.speaking or time.time() - mouth.last_spoke < 0.6
            loud = level > max(noise * (6 if echoing else 3), 500)
            if follow and loud:
                self.app.set_state("hearing")
                self._hear(stream, stt, [*pre, chunk], noise, wake_word=False)
                pre.clear()
            elif loud:
                frames, quiet, peak = [chunk], 0, level
                # Up to 1.6 s, or until 0.48 s of silence. Staying in needs a lower bar than
                # getting in: a quiet laptop mic dips below the trigger level mid-word.
                while len(frames) < 20 and quiet < 6:
                    c = stream.read(CHUNK)[0][:, 0]
                    frames.append(c)
                    lv = float(np.sqrt(np.mean(c.astype(np.float32) ** 2)))
                    peak = max(peak, lv)
                    quiet = quiet + 1 if lv < max(noise * 1.8, 250) else 0
                audio = np.concatenate([*pre, *frames]).astype(np.float32) / 32768.0
                audio = np.concatenate(
                    [audio, np.zeros(SR // 4, np.float32)]
                )  # Whisper mishears clipped endings
                log.info(
                    "Wake burst %.2fs, peak %.0f, noise %.0f",
                    len(audio) / SR,
                    peak,
                    noise,
                )
                frames = [*pre, *frames]
                pre.clear()
                heard = self.burst_text(wake, audio)
                if _WAKE_ANY.search(heard) and _is_owner(audio):
                    mouth.stop()
                    self.app.set_state("hearing")
                    self._hear(stream, stt, frames, noise, wake_word=True)
                elif (
                    mouth.speaking
                    and is_barge_in(
                        heard, [t for at, t in mouth.said if time.time() - at < 20]
                    )
                    and _is_owner(audio)
                ):
                    # You talked over Rei: stop and listen, no wake word needed.
                    log.info("Barge-in")
                    mouth.stop()
                    self.app.set_state("hearing")
                    self._hear(stream, stt, frames, noise, wake_word=False)
            else:
                pre.append(chunk)
                noise = noise * 0.98 + level * 0.02 if not mouth.speaking else noise
                self.app.set_state(
                    "speaking" if mouth.speaking else "follow" if follow else "idle"
                )

    def _hear(self, stream, stt, frames, noise, wake_word: bool) -> None:
        s = self.app.s
        start = last_voice = time.time()
        voiced = bool(frames)
        while time.time() - start < 20:
            chunk = stream.read(CHUNK)[0][:, 0]
            frames.append(chunk)
            if float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) > max(
                noise * 2.5, 400
            ):
                last_voice, voiced = time.time(), True
            if voiced and time.time() - last_voice > s["pause_s"]:
                break
            if not voiced and time.time() - start > 5:
                self.app.set_state("idle")
                if wake_word:
                    self.app.mouth.say("Sí. Te escucho.")
                    self.app.conversing = True
                return
        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        self.app.set_state("thinking")
        # beam 5 + the words Ultron hears most: as fast as greedy here, fewer mishearings
        # ("bug boundary"). For more accuracy set ULTRON_DESKTOP_STT=small (about 4x slower on CPU).
        segs, _ = stt.transcribe(
            audio,
            language="es",
            beam_size=5,
            vad_filter=True,
            initial_prompt=_STT_HINTS,
            hotwords=os.environ.get("ULTRON_STT_HOTWORDS", "").strip() or None,
        )
        text = " ".join(seg.text for seg in segs).strip()
        text = _WAKE_PREFIX.sub("", text).strip()
        log.info("Heard: %s", text[:200])
        if not text or _HALLUCINATION.match(text):
            if wake_word:
                self.app.mouth.say("Sí. Te escucho.")
                self.app.conversing = True
            return
        if not _is_owner(audio):
            log.info("Ignored: not the owner's voice")
            return
        if _LEARN.search(text):
            open_hud()
        if self.app.mouth.echo(text):
            log.info("Ignored: Rei's own voice")
            return
        if _STOP.match(text):
            self.app.mouth.stop()
            self.app.conversing = False
            return
        self.app.conversing = True
        threading.Thread(target=self.app.brain.ask, args=(text,), daemon=True).start()


# -- HUD window + floating widget ------------------------------------------------------------------

EDGE = next(
    (
        p
        for p in (
            Path(os.environ.get("ProgramFiles(x86)", ""))
            / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", ""))
            / "Microsoft/Edge/Application/msedge.exe",
        )
        if p.is_file()
    ),
    None,
)


def _hud_window() -> int:
    """The open HUD app window (Edge, titled "REI"), or 0."""
    from ctypes import wintypes

    user32, found = ctypes.windll.user32, []

    def check(hwnd, _):
        title, cls = ctypes.create_unicode_buffer(64), ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, title, 64)
        user32.GetClassNameW(hwnd, cls, 64)
        if title.value == "REI" and cls.value == "Chrome_WidgetWin_1":
            found.append(hwnd)
        return True

    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(check)
    user32.EnumWindows(proc, 0)
    return found[0] if found else 0


def open_hud() -> None:
    """Open the HUD in its own app window (no tabs, no address bar) once the web server
    is up, or bring the one already open to the front."""
    if hwnd := _hud_window():
        user32 = ctypes.windll.user32
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        # Windows only lets a background app raise a window right after a key press.
        user32.keybd_event(0x12, 0, 0, 0)  # Alt down
        user32.keybd_event(0x12, 0, 2, 0)  # Alt up
        user32.SetForegroundWindow(hwnd)
        return

    def go():
        # Wait for Ultron's own HUD. Another app (e.g. a different vite site) may hold
        # the default port, so check the page itself, not just that the port is open.
        url = HUD
        for _ in range(120):
            env = os.environ.get("ULTRON_HUD_PORT", "")
            ports = [int(env)] if env.isdigit() else range(5173, 5183)
            port = next((p for p in ports if _is_hud(p)), None)
            if port:
                url = (
                    f"http://localhost:{port}/ultron?app=1"  # app=1: the page can float
                )
                break
            time.sleep(1)
        if EDGE:  # fixed exe paths, arg lists, no shell (semgrep false positive)
            subprocess.Popen(
                [str(EDGE), f"--app={url}", "--window-size=1280,820"],  # nosemgrep
                creationflags=NOWIN,
            )
        else:
            webbrowser.open(url)

    threading.Thread(target=go, daemon=True, name="ultron-open-hud").start()


_HUD_RECT: list[int] = []  # where the HUD window was before it floated


def float_hud(on: bool) -> None:
    """Vision mode while Ultron works on the PC: shrink the HUD window to a small camera
    that stays on top of every app (drag it by its title bar), then put it back."""
    from ctypes import wintypes

    user32, hwnd = ctypes.windll.user32, _hud_window()
    if not hwnd or on == bool(_HUD_RECT):
        return
    flags = 0x0010 | 0x0040  # SWP_NOACTIVATE | SWP_SHOWWINDOW: never steal focus
    pos = (
        ctypes.WINFUNCTYPE(  # typed, so HWND_TOPMOST (-1) reaches Windows as a pointer
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.HWND,
            *[ctypes.c_int] * 4,
            wintypes.UINT,
        )(("SetWindowPos", user32))
    )
    if on:
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        _HUD_RECT[:] = [r.left, r.top, r.right - r.left, r.bottom - r.top]
        user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE: un-maximize first
        work = wintypes.RECT()
        user32.SystemParametersInfoW(0x30, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
        k = user32.GetDpiForSystem() / 96
        w, h = round(400 * k), round(290 * k)
        x, y = work.right - w - round(16 * k), work.bottom - h - round(16 * k)
        pos(hwnd, -1, x, y, w, h, flags)  # HWND_TOPMOST
    else:
        pos(hwnd, -2, *_HUD_RECT, flags)  # HWND_NOTOPMOST
        _HUD_RECT.clear()


REI_STATE_ANIMATIONS = {
    "idle": "idle",
    "listening": "waving",
    "wake": "waving",
    "hearing": "waving",
    "thinking": "waiting",
    "speaking": "waving",
    "pilot": "running",
    "tool": "running",
    "error": "failed",
}
REI_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "rei_pet"


def _rei_gif_path(animation: str) -> Path:
    """Resolve a state name to an on-disk GIF using this module's location."""
    name = REI_STATE_ANIMATIONS.get(animation, animation)
    return (REI_ASSETS / "previews" / f"{name}.gif").resolve()


def rei_frames(animation: str, size: int):
    """Load every transparent pixel frame for a Rei animation or Ultron state."""
    from PIL import Image, ImageOps, ImageSequence

    frames = []
    path = _rei_gif_path(animation)
    with Image.open(path) as im:
        for frame in ImageSequence.Iterator(im):
            sprite = ImageOps.contain(
                frame.convert("RGBA"), (size, size), Image.Resampling.NEAREST
            )
            canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            canvas.alpha_composite(
                sprite, ((size - sprite.width) // 2, (size - sprite.height) // 2)
            )
            frames.append(canvas)
    if len(frames) <= 1:
        raise ValueError(f"Rei animation has no frames: {path}")
    return frames


def rei_frame_durations(animation: str) -> list[int]:
    """Read GIF frame delays in milliseconds, with a safe minimum delay."""
    from PIL import Image, ImageSequence

    path = _rei_gif_path(animation)
    with Image.open(path) as im:
        durations = [max(40, int(frame.info.get("duration", 100))) for frame in ImageSequence.Iterator(im)]
    if len(durations) <= 1:
        raise ValueError(f"Rei animation has no frame timing: {path}")
    return durations


class Widget:
    """Transparent, always-on-top Rei companion. Click toggles the mic; drag moves her."""

    KEY = "#010203"  # this colour is see-through on Windows
    ALPHA = {
        "idle": 0.9,
        "follow": 1.0,
        "hearing": 1.0,
        "thinking": 1.0,
        "speaking": 1.0,
        "paused": 0.55,
        "error": 0.9,
        "starting": 0.6,
    }
    SIZE = 144

    def __init__(self, app: UltronApp):
        import tkinter as tk

        self.app = app
        self.SIZE = round(
            self.SIZE * ctypes.windll.user32.GetDpiForSystem() / 96
        )  # preserve a crisp pixel-art scale at every display DPI
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = tk.Toplevel(self.root)
        self.win.overrideredirect(True)
        self.win.attributes(
            "-topmost", True, "-transparentcolor", self.KEY, "-alpha", 0.4
        )
        self.win.configure(bg=self.KEY)
        self.LABEL_H = round(self.SIZE * 0.18)
        self.canvas = tk.Canvas(
            self.win,
            width=self.SIZE,
            height=self.SIZE + self.LABEL_H,
            bg=self.KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self.img = self.canvas.create_image(0, 0, anchor="nw")
        # Small companion name, with a shadow for legibility on any wallpaper.
        font = ("Segoe UI", max(9, round(self.SIZE * 0.09)), "bold")
        ty = self.SIZE + self.LABEL_H // 2
        self.canvas.create_text(
            self.SIZE // 2 + 1, ty + 1, text="REI", fill="#1a0202", font=font
        )
        self.canvas.create_text(
            self.SIZE // 2, ty, text="REI", fill="#e8f1ff", font=font
        )
        # Compact text chat sits below Rei, inside the same floating window.
        self.chat = tk.Frame(self.win, bg="#17212b", highlightthickness=1,
                             highlightbackground="#527b9b")
        self.chat.pack(fill="x", padx=3, pady=(1, 0))
        self.entry = tk.Entry(self.chat, bg="#17212b", fg="#d9e8f4",
                              insertbackground="#d9e8f4", relief="flat",
                              highlightthickness=0, font=("Segoe UI", 9))
        self.entry.pack(side="left", fill="x", expand=True, padx=(6, 3), pady=4)
        self.placeholder = "Escribir..."
        self.entry.insert(0, self.placeholder)
        self.entry.configure(fg="#8da4b5")
        self.entry.bind("<FocusIn>", self._chat_focus_in)
        self.entry.bind("<FocusOut>", self._chat_focus_out)
        self.entry.bind("<Return>", self._chat_send)
        self.send_button = tk.Button(self.chat, text="Escribir", command=self._chat_send,
                                     bg="#263b4a", fg="#d9e8f4", activebackground="#34566b",
                                     activeforeground="#ffffff", relief="flat", bd=0,
                                     font=("Segoe UI", 8), padx=6, pady=2)
        self.send_button.pack(side="right", padx=(0, 4), pady=2)
        self.bubble = tk.Frame(self.win, bg="#17212b", highlightthickness=1,
                               highlightbackground="#527b9b")
        self.bubble_text = tk.Label(self.bubble, text="", bg="#17212b", fg="#e5eef5",
                                    justify="left", wraplength=self.SIZE - 24,
                                    font=("Segoe UI", 9), padx=8, pady=5)
        self.bubble_text.pack(side="left", fill="both", expand=True)
        self.bubble_close = tk.Button(self.bubble, text="×", command=self._bubble_close,
                                      bg="#17212b", fg="#9fb6c7", activebackground="#263b4a",
                                      relief="flat", bd=0, padx=5)
        self.bubble_close.pack(side="right", anchor="n")
        self.bubble_timer = None
        self.bubble_open = False
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x, y = app.s.get("widget_pos") or (sw - self.SIZE - 24, sh - self.SIZE - 90)
        # keep it on screen, counting every monitor (the virtual desktop)
        m = ctypes.windll.user32.GetSystemMetrics
        vx, vy, vw, vh = m(76), m(77), m(78), m(79)
        x, y = (
            min(max(vx, x), vx + vw - self.SIZE),
            min(max(vy, y), vy + vh - self.SIZE),
        )
        self.win.geometry(f"{self.SIZE + 6}x{self.SIZE + self.LABEL_H + 38}+{x}+{y}")
        self.frames: dict[str, list] = {}
        self.tick, self.press, self.shown = 0, None, None
        self.frame_index = 0
        self.frame_state = None
        self.frame_deadline = 0.0
        # Decode and scale GIFs away from Tk's UI thread.
        self.pil: dict[str, list] = {}
        self.frame_durations: dict[str, list[int]] = {}
        self.pil_ready = threading.Event()

        def render():
            try:
                for animation in ("idle", "waving", "waiting", "running", "jumping", "failed"):
                    self.pil[animation] = rei_frames(animation, self.SIZE)
                    self.frame_durations[animation] = rei_frame_durations(animation)
            except Exception:
                log.exception("Rei animation loading failed")
            finally:
                self.pil_ready.set()

        threading.Thread(target=render, daemon=True, name="rei-widget").start()
        self._pill_init(tk, sw)
        self.menu = tk.Menu(self.win, tearoff=0)
        self.menu.add_command(label="Abrir REI", command=open_hud)
        self.menu.add_command(label="Hide this widget", command=app.toggle_widget)
        for ev, fn in (
            ("<ButtonPress-1>", self._down),
            ("<B1-Motion>", self._drag),
            ("<ButtonRelease-1>", self._up),
            ("<Button-3>", lambda e: self.menu.tk_popup(e.x_root, e.y_root)),
        ):
            self.canvas.bind(ev, fn)
        for child in (self.chat, self.entry, self.send_button, self.bubble, self.bubble_text, self.bubble_close):
            child.bind("<ButtonPress-1>", self._chat_mouse_down, add="+")
        self._frame()

    def _chat_mouse_down(self, _event):
        # Entry clicks should focus the editor, not toggle listening or start a drag.
        self.press = None

    def _chat_focus_in(self, _event):
        if self.entry.get() == self.placeholder:
            self.entry.delete(0, "end")
            self.entry.configure(fg="#d9e8f4")

    def _chat_focus_out(self, _event):
        if not self.entry.get().strip():
            self.entry.delete(0, "end")
            self.entry.insert(0, self.placeholder)
            self.entry.configure(fg="#8da4b5")

    def _bubble_close(self):
        self.bubble_open = False
        self.bubble.pack_forget()
        if self.bubble_timer:
            self.root.after_cancel(self.bubble_timer)
            self.bubble_timer = None

    def _show_bubble(self, text, final=False):
        if not self.bubble_open:
            self.bubble.pack(fill="x", padx=3, pady=(0, 2), before=self.canvas)
            self.bubble_open = True
        self.bubble_text.configure(text=text[-360:])
        if self.bubble_timer:
            self.root.after_cancel(self.bubble_timer)
        if final:
            self.bubble_timer = self.root.after(9000, self._bubble_close)

    def _chat_send(self, _event=None):
        text = self.entry.get().strip()
        if not text or text == self.placeholder:
            return "break"
        self.entry.delete(0, "end")
        self.entry.configure(fg="#d9e8f4")
        self.send_button.configure(state="disabled")
        self._show_bubble("Pensando…")
        self.app.set_state("thinking")

        def request():
            try:
                answer = self.app.brain.ask(
                    text, on_text=lambda value: self.root.after(0, self._show_bubble, value)
                )
            except Exception:
                log.exception("Desktop text chat failed")
                answer = "No puedo conectar con mi sistema ahora."
                self.app.mouth.say(answer)
            self.root.after(0, self._show_bubble, answer, True)
            self.root.after(0, self.send_button.configure, {"state": "normal"})

            def finish_voice():
                if self.app.mouth.speaking:
                    self.app.set_state("speaking")
                    self.root.after(250, finish_voice)
                else:
                    self.app.set_state("idle")
            self.root.after(100, finish_voice)

        threading.Thread(target=request, daemon=True, name="rei-text-chat").start()
        return "break"

    def _pill_init(self, tk, sw: int) -> None:  # noqa: ANN001
        """Pilot mode's pill (drawn by pilot_pill): top centre, see-through to clicks."""
        from ultron import pilot_pill

        self.pill_k = self.SIZE / 96
        w, h = round(pilot_pill.W * self.pill_k), round(pilot_pill.H * self.pill_k)
        self.pill = tk.Toplevel(self.root)
        self.pill.overrideredirect(True)
        self.pill.attributes("-topmost", True, "-transparentcolor", self.KEY)
        self.pill.configure(bg=self.KEY)
        self.pill_label = tk.Label(self.pill, bg=self.KEY, bd=0, highlightthickness=0)
        self.pill_label.pack()
        self.pill.geometry(f"{w}x{h}+{(sw - w) // 2}+{round(10 * self.pill_k)}")
        self.pill.withdraw()
        self.pill_shown = False
        self.pill_last: tuple = ()
        self.pill.update_idletasks()
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(self.pill.winfo_id())
        ex = user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE: layered, click-through
        user32.SetWindowLongW(hwnd, -20, ex | 0x80000 | 0x20)

    def _pill_frame(self) -> None:
        from PIL import ImageTk

        from ultron import pilot_pill

        status, info = self.app.pilot, self.app.pilot_info
        if bool(status) != self.pill_shown:
            (self.pill.deiconify if status else self.pill.withdraw)()
            self.pill_shown = bool(status)
        if not status:
            return
        working = pilot_pill.mood(status) == "busy" and status != "ready"
        secs = (
            time.time() - info["since"] if working and info["since"] else info["took"]
        )
        frame = (status, info["step"], round(secs, 1), self.tick if working else 0)
        if frame == self.pill_last:  # idle: nothing moves, nothing to draw
            return
        self.pill_last = frame
        self.pill.attributes("-topmost", True)
        img = pilot_pill.render(status, info["step"], secs, self.tick, self.pill_k)
        self.pill_img = ImageTk.PhotoImage(img)  # kept: Tk drops unreferenced images
        self.pill_label.configure(image=self.pill_img)

    def _down(self, e):
        self.press = [e.x_root, e.y_root, self.win.winfo_x(), self.win.winfo_y(), False]

    def _drag(self, e):
        x0, y0, wx, wy, moved = self.press
        dx, dy = e.x_root - x0, e.y_root - y0
        if moved or abs(dx) + abs(dy) > 4:
            self.press[4] = True
            self.win.geometry(f"+{wx + dx}+{wy + dy}")

    def _up(self, _e):
        if self.press and self.press[4]:
            self.app.s["widget_pos"] = [self.win.winfo_x(), self.win.winfo_y()]
            save_settings(self.app.s)
        else:
            self.app._toggle("listening")(None, None)
        self.press = None

    def _frame(self):
        if self.app.done:
            self.root.destroy()
            return
        self._pill_frame()
        state = self.app.state or "starting"
        animation = {
            "idle": "idle",
            "starting": "idle",
            "paused": "idle",
            "hearing": "waving",
            "follow": "waiting",
            "thinking": "waiting",
            "speaking": "waving",
            "error": "failed",
        }.get(state, "idle")
        if self.app.pilot:
            animation = "running"
        animation = REI_STATE_ANIMATIONS.get(animation, animation)
        visible = self.app.s.get("widget", True)
        if visible != self.shown:
            (self.win.deiconify if visible else self.win.withdraw)()
            self.shown = visible
        if visible:
            self.win.attributes("-topmost", True, "-alpha", 1.0)
            from PIL import ImageTk

            # Tk images must be created on the UI thread. Convert all six
            # decoded animations once, then only swap cached references per tick.
            if self.pil_ready.is_set() and self.pil and not self.frames:
                self.frames = {
                    look: [ImageTk.PhotoImage(frame) for frame in images]
                    for look, images in self.pil.items()
                }
            frames = self.frames.get(animation) or self.frames.get("idle")
            if frames:
                self.tick += 1
                now = time.monotonic()
                durations = self.frame_durations.get(animation, ())
                if animation != self.frame_state:
                    self.frame_state = animation
                    self.frame_index = 0
                    delay = durations[0] if durations else 100
                    self.frame_deadline = now + delay / 1000
                elif len(frames) > 1 and now >= self.frame_deadline:
                    self.frame_index = (self.frame_index + 1) % len(frames)
                    delay = durations[self.frame_index % len(durations)] if durations else 100
                    self.frame_deadline = now + delay / 1000
                self.canvas.itemconfigure(
                    self.img, image=frames[self.frame_index % len(frames)]
                )
        self.root.after(70, self._frame)

    def run(self):
        self.root.mainloop()


# -- tray app -----------------------------------------------------------------------------------


class UltronApp:
    COLORS = {
        "idle": (255, 40, 30),
        "follow": (255, 90, 40),
        "hearing": (255, 70, 50),
        "thinking": (255, 150, 30),
        "speaking": (255, 30, 20),
        "paused": (110, 110, 110),
        "error": (180, 0, 200),
        "starting": (110, 110, 110),
    }
    TIPS = {
        "idle": 'REI: di "Rei"',
        "follow": "REI: escuchando tu respuesta",
        "hearing": "REI: te escucha",
        "thinking": "REI: pensando",
        "speaking": "REI: hablando",
        "paused": "REI: micrófono apagado",
        "error": "REI: problema con el micrófono (ver desktop.log)",
        "starting": "REI: iniciando",
    }

    def __init__(self):
        self.started = time.time()
        self.s = load_settings()
        self.mouth = Mouth(self.s)
        self.brain = Brain(self.mouth)
        self.ears = Ears(self)
        self.hud_listening = False
        self.pilot = ""  # Pilot mode's status while it is on ("" = off)
        self.pilot_info = {"step": 0, "since": 0.0, "took": 0.0}
        self.conversing = False
        self.state = ""
        self.icon = None
        self.done = False

    def _image(self, rgb):
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), outline=rgb + (255,), width=6)
        d.ellipse((22, 22, 42, 42), fill=rgb + (255,))
        return img

    def set_state(self, state: str) -> None:
        if state == self.state or self.icon is None:
            return
        self.state = state
        report_state(state)
        self.icon.icon = self._image(self.COLORS[state])
        self.icon.title = self.TIPS[state]

    def _events(self) -> None:
        """Speak reminders / morning brief and pause while the HUD listens."""
        vision = False
        last_connection_warning = 0.0
        while True:
            try:
                d = httpx.get(
                    f"{API}/v1/ultron/events", params={"client": "desktop"}, timeout=5
                ).json()
                self.hud_listening = bool(d.get("hud_listening"))
                vision = bool(d.get("vision_on"))
                float_hud(vision and bool(d.get("vision_mini")))
                self.pilot = (
                    (d.get("pilot_status") or "ready") if d.get("pilot_on") else ""
                )
                self.pilot_info = {
                    k: d.get(f"pilot_{k}") or 0 for k in ("step", "since", "took")
                }
                if d.get("restart_at", 0) > self.started:  # "Ultron, restart yourself"
                    self._restart()
                for ev in d.get("events", []):
                    if (
                        time.time() - ev.get("ts", 0) < 600
                    ):  # don't read out stale reminders
                        self.mouth.say(_persona(ev["text"]))
                        if self.icon is not None:
                            self.icon.notify(ev["text"][:250], "REI")
            except Exception:
                # The widget is deliberately shown before the server is ready.
                # Keep retrying so a slow server startup never strands it in a
                # permanent connecting state, but leave a useful diagnostic.
                now = time.monotonic()
                if now - last_connection_warning >= 30:
                    log.warning("Backend %s is not ready; desktop will retry", API)
                    last_connection_warning = now
            # the float and Pilot's pill follow quickly
            time.sleep(1 if vision or self.pilot else 2)

    def _restart(self) -> None:
        """Finish speaking, stop the services this app started, and exit: the watchdog
        starts a fresh copy, which starts the server again on the current code.
        ponytail: a server this app didn't start keeps running its old code."""
        end = time.time() + 15
        while self.mouth.speaking and time.time() < end:
            time.sleep(0.2)
        log.info("Restarting on request")
        stop_services()
        stop_server()
        os._exit(3)  # nonzero: the watchdog restarts us

    def _set_pilot(self, on: bool) -> None:
        try:
            r = httpx.post(f"{API}/v1/ultron/pilot", params={"on": on}, timeout=5)
            self.pilot = ("ready" if r.json().get("on") else "") if r.is_success else ""
            self.mouth.say(r.json().get("say", ""))
        except Exception:
            log.warning("Couldn't switch Pilot mode", exc_info=True)

    def _toggle(self, key: str):
        def fn(_icon, _item):
            self.s[key] = not self.s[key]
            save_settings(self.s)
            if key == "listening":
                if self.s[key] and not self.ears.disabled:
                    self.ears.enabled.set()
                elif self.s[key]:
                    self.s[key] = False
                    save_settings(self.s)
                    self.mouth.say(
                        "La escucha local está desactivada. Usa el HUD o la barra de texto."
                    )
                else:
                    self.ears.enabled.clear()
                    self.ears.restart.set()
                    self.mouth.stop()

        return fn

    def _set_mic(self, name: str):
        def fn(_icon, _item):
            self.s["mic"] = name
            save_settings(self.s)
            self.ears.restart.set()

        return fn

    def menu(self):
        import pystray
        from pystray import MenuItem as Item

        mics = [
            Item(
                n,
                self._set_mic(n),
                checked=lambda _i, n=n: self.s["mic"] == n,
                radio=True,
            )
            for n in list_mics()
        ]
        return pystray.Menu(
            Item("Abrir REI", lambda *_: open_hud(), default=True),
            Item(
                "Floating widget",
                lambda *_: self.toggle_widget(),
                checked=lambda _i: self.s.get("widget", True),
            ),
            Item(
                'Escucha ("Rei")',
                self._toggle("listening"),
                checked=lambda _i: self.s["listening"],
            ),
            Item("Microphone", pystray.Menu(*mics)),
            Item(
                "Start with Windows",
                lambda *_: set_autostart(not autostart_on()),
                checked=lambda _i: autostart_on(),
            ),
            Item(
                "Pilot mode (I drive the PC)",
                lambda *_: self._set_pilot(not self.pilot),
                checked=lambda _i: bool(self.pilot),
            ),
            pystray.Menu.SEPARATOR,
            Item(
                "Acerca de OpenJarvis",
                lambda *_: webbrowser.open(
                    "https://github.com/codeWithNitish01/OpenUltron#support-ultron"
                ),
            ),
            Item("Salir de REI", self.quit),
        )

    def toggle_widget(self) -> None:
        self.s["widget"] = not self.s.get("widget", True)
        save_settings(self.s)

    def quit(self, icon, _item) -> None:
        self.mouth.stop()
        stop_services()
        self.done = True
        icon.stop()

    def _boot(self) -> None:
        self.set_state("idle")
        # Set API/HUD and launch uvicorn before the event poller makes its first
        # request. ensure_services only starts child processes; it never waits
        # for their sockets, so this does not delay the widget or audio startup.
        try:
            ensure_services(start_hud="--open" in sys.argv)
        except Exception:
            log.exception("Could not start backend services; event polling remains active")
        threading.Thread(target=self._events, daemon=True, name="ultron-events").start()
        if not self.ears.disabled:
            threading.Thread(target=self.ears.run, daemon=True, name="ultron-ears").start()
        self.mouth.say("Rei está lista.")

    def run(self) -> None:
        import pystray

        self.icon = pystray.Icon(
            "ultron",
            self._image(self.COLORS["starting"]),
            "REI: iniciando",
            self.menu(),
        )
        threading.Thread(target=self._boot, daemon=True, name="ultron-boot").start()
        self.icon.run_detached()  # tray runs in the background; the widget needs the main thread
        Widget(self).run()


def watchdog() -> None:
    """Run the app in a child process and start it again if it crashes.

    The audio and tray libraries are native code; a crash there (Windows heap corruption)
    can't be caught in Python. Quit from the tray exits with 0 and ends this too.
    """
    args = [a for a in sys.argv[1:] if a != "--child"]
    crashes: list[float] = []
    while True:
        rc = subprocess.call(
            [sys.executable, "-m", "ultron.ultron_desktop", "--child", *args]
        )
        if rc == 0:
            return
        now = time.time()
        crashes = [t for t in crashes if now - t < 300] + [now]
        log.error("Ultron desktop exited with code %#x; restarting", rc & 0xFFFFFFFF)
        if len(crashes) > 5:  # crashing over and over: stop instead of looping forever
            log.error("Ultron desktop keeps crashing; giving up")
            return
        time.sleep(3)


def main() -> None:
    HOME_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        handlers=[RotatingFileHandler(
            HOME_DIR / "desktop.log", maxBytes=5 * 1024 * 1024,
            backupCount=2, encoding="utf-8"
        )],
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # no line per 4-second poll
    if "--child" not in sys.argv:
        watchdog()
        return
    # One copy only (a second one would answer every question twice).
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\UltronDesktop")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        if "--open" in sys.argv:  # already running: the shortcut just opens the window
            open_hud()
            time.sleep(3)
        return
    try:  # draw the orb at real pixels (sharp) instead of letting Windows stretch it
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    load_env()
    if "--open" in sys.argv:
        open_hud()
    try:
        UltronApp().run()
    except Exception:
        log.exception("Ultron desktop crashed")
        raise


if __name__ == "__main__":
    if "--check" in sys.argv:  # quick self-check, no mic or tray
        assert (
            _WAKE_PREFIX.sub("", "Oye Rei, dime la hora").strip()
            == "dime la hora"
        )
        assert (
            _WAKE_PREFIX.match(" Hey Rei Ayanami")
            and _WAKE_PREFIX.match("Oye Rey, hola")
            and _WAKE_PREFIX.match("Ray, dime")
            and _WAKE_ANY.search("pregúntale a Rei")
            and not _WAKE_PREFIX.match("reina de corazones")
        )
        assert _HALLUCINATION.match("Thank you.") and not _HALLUCINATION.match(
            "thank you for the help"
        )
        assert _STOP.match("stop") and not _STOP.match("stop the music")
        print("mic:", pick_mic(""), list_mics())
        print("desktop checks ok")
    else:
        main()
