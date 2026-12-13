"""Télécharge (ou termine de télécharger) le modèle d'embedding et le reranker, avec reprises.

Réessaie tant que le téléchargement échoue (connexion instable), puis vérifie que les deux modèles
se chargent HORS LIGNE. En cas de succès, crée storage/models_ok : les scripts de démo passent
alors Hugging Face en mode hors ligne (plus aucune connexion nécessaire).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MARKER = ROOT / "storage" / "models_ok"
CHECK = (
    "from unidoc.models import get_embed_model, get_reranker; "
    "e = get_embed_model(); print('embedding OK', len(e.get_text_embedding('test'))); "
    "r = get_reranker(); r._model.predict([('a', 'b')]); print('reranker OK')"
)


def load_online() -> None:
    from unidoc.models import get_embed_model, get_reranker
    get_embed_model.cache_clear()
    get_reranker.cache_clear()
    get_embed_model().get_text_embedding("test")
    get_reranker()._model.predict([("a", "b")])


def check_offline() -> bool:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    res = subprocess.run([sys.executable, "-c", CHECK], cwd=ROOT, env=env, capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "échec")
    return res.returncode == 0


def main(max_attempts: int = 40) -> None:
    MARKER.unlink(missing_ok=True)
    for attempt in range(1, max_attempts + 1):
        if check_offline():
            MARKER.parent.mkdir(parents=True, exist_ok=True)
            MARKER.write_text("ok", encoding="utf-8")
            print("\n✓ Les deux modèles sont complets et fonctionnent hors ligne.")
            return
        print(f"\n--- Tentative de téléchargement {attempt}/{max_attempts} ---", flush=True)
        try:
            load_online()
        except Exception as exc:  # coupure réseau : on attend et on reprend
            print(f"Interrompu ({type(exc).__name__}) : nouvelle tentative dans 20 s…", flush=True)
            time.sleep(20)
    print("\n✗ Téléchargement impossible : réessayez sur une meilleure connexion.")
    sys.exit(1)


if __name__ == "__main__":
    main()
