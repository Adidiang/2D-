"""2D game art pipeline: template-based SD generation + optional Qwen intent + Qwen-VL QC."""


def register(app):
    from modules.game_art_pipeline.routes import register as _register

    _register(app)


__all__ = ["register"]
