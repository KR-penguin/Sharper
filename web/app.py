"""Flask app: thin HTTP layer over GameService.

Routes validate/parse input, call the service, and return the serialized state.
No game logic lives here.
"""
from __future__ import annotations

import os
import uuid
from typing import Dict

from flask import Flask, jsonify, render_template, request, session

from .game_service import GameService
from .view_model import serialize

_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "latest.pt")
_GAMES: Dict[str, GameService] = {}


def _load_model():
    if not os.path.exists(_MODEL_PATH):
        return None
    try:
        from ai.model import load_model
        return load_model(_MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully to a heuristic AI
        print(f"[warn] could not load model ({exc}); using heuristic AI")
        return None


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("POKER_SECRET", "tazza-dev-secret")
    model = _load_model()
    app.config["MODEL_LOADED"] = model is not None

    def get_game() -> GameService:
        gid = session.get("gid")
        if gid is None or gid not in _GAMES:
            gid = uuid.uuid4().hex
            session["gid"] = gid
            _GAMES[gid] = GameService(model=model)
            _GAMES[gid].new_game()
        return _GAMES[gid]

    @app.route("/")
    def index():
        return render_template("index.html", model_loaded=app.config["MODEL_LOADED"])

    @app.post("/api/new")
    def api_new():
        gid = uuid.uuid4().hex
        session["gid"] = gid
        _GAMES[gid] = GameService(model=model)
        _GAMES[gid].new_game()
        return jsonify(serialize(_GAMES[gid]))

    @app.get("/api/state")
    def api_state():
        return jsonify(serialize(get_game()))

    @app.post("/api/start_hand")
    def api_start_hand():
        body = request.get_json(silent=True) or {}
        rig = body.get("rig")
        get_game().start_hand(human_rig=rig)
        return jsonify(serialize(get_game()))

    @app.post("/api/action")
    def api_action():
        body = request.get_json(silent=True) or {}
        kind = body.get("kind", "")
        amount = body.get("amount")
        get_game().human_action(kind, amount)
        return jsonify(serialize(get_game()))

    @app.post("/api/stash")
    def api_stash():
        get_game().human_stash()
        return jsonify(serialize(get_game()))

    @app.post("/api/swap")
    def api_swap():
        body = request.get_json(silent=True) or {}
        idx = int(body.get("hole_index", 0))
        get_game().human_swap(idx)
        return jsonify(serialize(get_game()))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
