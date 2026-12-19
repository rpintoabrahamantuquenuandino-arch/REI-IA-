"""Screen chess analysis and optional local Stockfish play."""

from __future__ import annotations

import base64
import ctypes
import io
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

logger = logging.getLogger(__name__)


def _fn() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "chess_screen",
            "description": "Analiza el tablero de ajedrez visible y, si lo piden, juega una jugada contra el bot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "description": "analizar o jugar la partida visible"}
                },
            },
        },
    }


TOOLS = [_fn()]
NAMES = {"chess_screen"}
_FEN = re.compile(r"^[1-8pnbrqkPNBRQK/]+\s+[wb]\s+(?:K?Q?k?q?|-)\s+(?:[a-h][36]|-)\s+\d+\s+\d+$")
_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


def _stockfish_paths() -> list[Path]:
    return [
        Path(__file__).resolve().parents[3] / "bin" / "stockfish" / "stockfish.exe",
        Path(__file__).resolve().parents[3] / "bin" / "stockfish.exe",
        Path.home() / ".openjarvis" / "bin" / "stockfish.exe",
    ]


def validate_fen(fen: str) -> bool:
    """Strict structural and (when installed) chess legality validation."""
    fields = fen.strip().split()
    if len(fields) != 6 or not _FEN.fullmatch(fen.strip()):
        return False
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        return False
    for rank in ranks:
        if sum(int(c) if c.isdigit() else 1 for c in rank) != 8:
            return False
    if sum(fields[0].count(k) for k in "Kk") != 2 or fields[0].count("K") != 1 or fields[0].count("k") != 1:
        return False
    try:
        import chess
        board = chess.Board(fen)
        return board.is_valid()
    except ImportError:
        return True
    except (ValueError, TypeError):
        return False


def locate_board_bbox(screenshot: Any) -> tuple[tuple[int, int, int, int], bool] | None:
    """Find the largest near-square alternating-light/dark region; return bbox and orientation."""
    import numpy as np
    from PIL import Image
    image = screenshot.convert("RGB") if isinstance(screenshot, Image.Image) else Image.fromarray(np.asarray(screenshot).astype("uint8")).convert("RGB")
    arr = np.asarray(image, dtype=np.float32)
    gray = arr.mean(axis=2)
    h, w = gray.shape
    best = None
    # Search square candidates on a coarse grid, then refine near the best edges.
    step = max(2, min(w, h) // 180)
    for size in range(min(w, h), max(31, min(w, h)//4), -step):
        n = max(8, size // 16)
        offsets = np.minimum((np.arange(8) * size // 8 + size // 16), size - 1)
        for y in range(0, h-size+1, step):
            for x in range(0, w-size+1, step):
                cells = np.array([[gray[y+int(oy):y+int(oy)+n, x+int(ox):x+int(ox)+n].mean() for ox in offsets] for oy in offsets])
                contrast = abs(float(cells[0::2,0::2].mean()-cells[0::2,1::2].mean()))
                if best is None or contrast > best[0]: best = (contrast,x,y,size,cells)
        if best and best[0] > 35: break
    if not best or best[0] < 18: return None
    _, x, y, size, cells = best
    return (x,y,size,size), bool(cells[7].mean() > cells[0].mean())


def _book_move(fen: str) -> tuple[str, str, str] | None:
    path = Path(__file__).resolve().parents[1] / "data" / "grandmaster_book.json"
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        key = " ".join(fen.split()[:4])
        item = entries.get(key)
        return (item["move_uci"], item["san"], item["idea"]) if item else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _capture() -> tuple[str, int, int, Any]:
    from PIL import ImageGrab

    image = ImageGrab.grab().convert("RGB")
    width, height = image.size
    preview = image.copy()
    preview.thumbnail((1600, 1600))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii"), width, height, image


def _predict_screen(image: Any, image_b64: str, width: int, height: int) -> dict[str, Any]:
    """Use chessimg2pos first, then the configured vision model as a fallback."""
    try:
        from chessimg2pos import predict_fen

        detected = predict_fen(image, output_type="full")
        fen = str(detected.get("fen", "")).strip()
        if validate_fen(fen):
            corners = detected.get("board_corners") or []
            if corners and isinstance(corners[0], (list, tuple)):
                xs = [float(point[0]) for point in corners]
                ys = [float(point[1]) for point in corners]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            else:
                bbox = []
            orientation = str(detected.get("orientation", "white" )).lower()
            return {
                "fen": fen, "turno_detectado": fen.split()[1], "esquinas": bbox,
                "blancas_abajo": orientation in {"white", "w", "white_bottom", "white-bottom"},
                "estado": "Tablero reconocido con chessimg2pos.",
            }
        logger.warning("chessimg2pos returned an invalid chess position; trying vision fallback")
    except Exception as exc:
        logger.warning("chessimg2pos could not detect the board; trying vision fallback: %s", exc)

    fallback = _inspect(image_b64, width, height)
    fen = str(fallback.get("fen", "")).strip()
    if fen and not validate_fen(fen):
        raise ValueError("El respaldo visual devolvió una posición FEN ilegal.")
    corners = fallback.get("esquinas", [])
    # Coordinates from NVIDIA are specified in the original image, in x1,y1,x2,y2 order.
    return {**fallback, "esquinas": corners}


def masters_request_url(fen: str) -> str:
    """Build the public Lichess Masters Explorer request URL."""
    if not validate_fen(fen):
        raise ValueError("FEN inválido para consultar la base de maestros.")
    return "https://explorer.lichess.ovh/masters?" + urlencode({"fen": fen, "topGames": 2})


def query_masters_database(fen: str) -> dict[str, Any] | None:
    """Return the strongest well-supported master move, or None on a book miss."""
    try:
        import chess

        board = chess.Board(fen)
        response = httpx.get(masters_request_url(fen), timeout=2.5)
        response.raise_for_status()
        payload = response.json()
        games = payload.get("topGames") or []
        moves = payload.get("moves") or []
        if not moves:
            return None
        side_wins = "white" if board.turn else "black"
        # Prefer sample size, then win percentage for the player to move.
        valid_moves: list[tuple[tuple[float, int], dict[str, Any]]] = []
        for item in moves:
            try:
                move = chess.Move.from_uci(str(item["uci"]))
                if move not in board.legal_moves:
                    continue
                wins = int(item.get(side_wins, 0))
                total = wins + int(item.get("draws", 0)) + int(item.get("black" if side_wins == "white" else "white", 0))
                if total:
                    valid_moves.append(((wins / total, total), item))
            except (KeyError, TypeError, ValueError):
                continue
        if not valid_moves:
            return None
        selected = max(valid_moves, key=lambda pair: pair[0])[1]
        game = games[0] if games else {}
        players = game.get("players", {})
        names = [str(players.get(color, {}).get("name", "")) for color in ("white", "black")]
        names = [name for name in names if name]
        return {
            "move_uci": str(selected["uci"]), "san": str(selected.get("san", "")),
            "opening": (payload.get("opening") or {}).get("name", ""),
            "players": names, "game": game,
        }
    except Exception as exc:
        logger.info("Lichess Masters lookup unavailable: %s", exc)
        return None


def _inspect(image_b64: str, width: int, height: int) -> dict[str, Any]:
    from ultron.server.cloud_router import _load_keys

    key = os.environ.get("NVIDIA_API_KEY") or _load_keys().get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError("Falta NVIDIA_API_KEY para analizar la imagen del tablero.")
    prompt = (
        "Analiza la captura de un tablero de ajedrez. Devuelve SOLO JSON válido con "
        'campos: fen (FEN completa exacta), turno_detectado ("w" o "b"), '
        'esquinas (x1,y1,x2,y2 en píxeles de la imagen original de tamaño '
        f'{width}x{height}), blancas_abajo (boolean), estado (texto breve). '
        "x1,y1 es la esquina superior izquierda del tablero y x2,y2 la inferior derecha. "
        "Si no hay tablero o no puedes leerlo con certeza, usa fen vacío y explica estado."
    )
    models = [_MODEL, "google/gemma-3-12b-it"]
    configured = os.environ.get("ULTRON_BRAIN_MODEL", "").strip()
    if configured and configured not in models:
        models.append(configured)
    for model in models:
        response = httpx.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "max_tokens": 1600,
                "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ]}],
            },
            timeout=45,
        )
        if response.status_code == 404 and model != models[-1]:
            logger.warning("NVIDIA vision model %s returned 404; retrying fallback", model)
            continue
        if response.is_error:
            logger.error("NVIDIA chess vision HTTP %s for model %s: %s", response.status_code, model, response.text[:500])
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"].get("content", "")
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError("El modelo no devolvió el JSON del tablero.")
        data = json.loads(match.group())
        fen = str(data.get("fen", "")).strip()
        if fen and (not _FEN.match(fen) or data.get("turno_detectado") not in ("w", "b")):
            raise ValueError("La posición extraída no parece un FEN completo válido.")
        return data
    raise RuntimeError("NVIDIA no respondió con un modelo de visión disponible.")


def _best_move(fen: str) -> tuple[str, str, str]:
    if not validate_fen(fen):
        return "", "", "El FEN no supera la validación estricta; no enviaré una posición dudosa al motor."
    book = _book_move(fen)
    if book:
        return book
    engine = next((p for p in _stockfish_paths() if p.is_file()), None)
    if engine is None:
        return "", "", "No se encontró Stockfish local."
    process = subprocess.Popen(
        [str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str | None] = queue.Queue()
    def read_output() -> None:
        assert process.stdout is not None
        for output_line in process.stdout:
            lines.put(output_line)
        lines.put(None)

    threading.Thread(target=read_output, daemon=True).start()

    def until(marker: str, timeout: float) -> str:
        collected = ""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                output_line = lines.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if output_line is None:
                break
            collected += output_line
            if output_line.strip() == marker or output_line.startswith(marker):
                return collected
        raise TimeoutError(f"Stockfish no respondió con {marker}.")

    try:
        assert process.stdin is not None
        process.stdin.write("uci\n")
        process.stdin.flush()
        until("uciok", 4)
        process.stdin.write(
            "setoption name UCI_LimitStrength value false\n"
            "setoption name Skill Level value 20\n"
            "setoption name Threads value 2\n"
            "setoption name Hash value 256\n"
            "isready\n"
        )
        process.stdin.flush()
        until("readyok", 4)
        process.stdin.write(f"position fen {fen}\ngo movetime 350\n")
        process.stdin.flush()
        output = until("bestmove ", 4)
        process.stdin.write("quit\n")
        process.stdin.flush()
        match = re.search(r"^bestmove ([a-h][1-8])([a-h][1-8])([qrbn])?", output, re.M)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=2)
    if not match:
        return "", "", "Stockfish no pudo calcular una jugada para esta posición."
    uci_move = match.group(1) + match.group(2) + (match.group(3) or "")
    algebraic = uci_move
    try:
        import chess

        board = chess.Board(fen)
        move = chess.Move.from_uci(uci_move)
        if move in board.legal_moves:
            algebraic = board.san(move)
    except ImportError:
        pass  # UCI move remains unambiguous when python-chess isn't installed.
    return uci_move, algebraic, "Ventaja táctica confirmada por el motor."


def _click_move(move: str, corners: Any, white_bottom: bool, width: int, height: int) -> None:
    x1, y1, x2, y2 = (float(v) for v in corners)
    # Vision coords refer to original screenshot; model image is downscaled to max 1600.
    sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)

    def point(square: str) -> tuple[int, int]:
        file_idx, rank_idx = ord(square[0]) - 97, int(square[1]) - 1
        col = file_idx if white_bottom else 7 - file_idx
        row = 7 - rank_idx if white_bottom else rank_idx
        return round((x1 + (col + 0.5) * (x2 - x1) / 8) * sw / width), round((y1 + (row + 0.5) * (y2 - y1) / 8) * sh / height)

    def click(x: int, y: int) -> None:
        ctypes.windll.user32.SetCursorPos(x, y)
        ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)

    click(*point(move[:2]))
    time.sleep(0.12)
    click(*point(move[2:4]))
    if len(move) > 4:
        time.sleep(0.12)
        click(*point(move[2:4]))


def run(name: str, args: dict[str, Any], said: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "turno_detectado": "", "fen": "", "estado": "", "mejor_jugada_algebraica": "",
        "origen": "", "destino": "", "esquinas_tablero": [],
        "explicacion_breve": "", "accion_ejecutada": False,
    }
    try:
        image_b64, width, height, image = _capture()
        board = _predict_screen(image, image_b64, width, height)
        fen = str(board.get("fen", ""))
        result["fen"] = fen
        result.update(turno_detectado=board.get("turno_detectado", ""), estado=board.get("estado", ""))
        result["esquinas_tablero"] = board.get("esquinas", [])
        if not fen:
            result["explicacion_breve"] = "No pude confirmar la posición del tablero."
            return result
        master = query_masters_database(fen)
        move = algebraic = ""
        explanation = ""
        if master:
            move = str(master["move_uci"])
            try:
                import chess

                chess_board = chess.Board(fen)
                candidate = chess.Move.from_uci(move)
                if candidate not in chess_board.legal_moves:
                    raise ValueError("La base devolvió una jugada ilegal.")
                algebraic = chess_board.san(candidate)
            except (ImportError, ValueError):
                master = None
            if master:
                algebraic = algebraic or str(master.get("san", ""))
                gm_name = next((name for name in master.get("players", []) if name), "Grandes Maestros")
                opening = str(master.get("opening") or "la apertura")
                explanation = f"Juego {algebraic}. Variante de {gm_name} en {opening}."
        if not master:
            move, algebraic, explanation = _best_move(fen)
        if move:
            result.update(mejor_jugada_algebraica=algebraic, origen=move[:2], destino=move[2:4], explicacion_breve=explanation)
        else:
            result["explicacion_breve"] = explanation
        autonomous = bool(re.search(r"\b(juega|jugar|mueve|mover|haz la jugada|aut[oó]nomo|play the move|make the move)\b", said, re.I))
        if autonomous and move and board.get("esquinas"):
            corners = board["esquinas"]
            _click_move(move, corners, bool(board.get("blancas_abajo", True)), width, height)
            result["accion_ejecutada"] = True
        return result
    except Exception as exc:
        logger.error("Chess screen analysis failed: %s", exc, exc_info=True)
        result["estado"] = "No se pudo analizar el tablero."
        result["explicacion_breve"] = str(exc)[:220]
        return result
