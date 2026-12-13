"""Test de l'interface Streamlit avec modèles simulés."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_app():
    import fake_models
    from streamlit.testing.v1 import AppTest
    from unidoc.config import CONFIG
    CONFIG.storage_dir = Path(__file__).resolve().parent / "_storage_app"
    fake_models.install()
    from unidoc.graphrag import build_graphrag, graph_exists
    from unidoc.ingest import build_index, index_exists
    if not index_exists():
        build_index()
    if not graph_exists():
        build_graphrag(progress=lambda m, f: None)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    [b for b in at.button if "Q1" in b.label][0].click().run()
    assert at.text_input[0].value.startswith("Quelle est la condition")
    [b for b in at.button if b.label.startswith("Lancer")][0].click().run()
    assert not at.exception, at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Réponse simulée" in md or "Le corpus" in md
    return at


if __name__ == "__main__":
    at = test_app()
    print("✓ app OK —", len(at.markdown), "blocs markdown,", len(at.dataframe), "tableaux")
