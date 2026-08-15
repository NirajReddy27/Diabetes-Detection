import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / 'app.py'


def test_app_exists_and_has_flask_app():
    assert APP_PATH.exists(), 'app.py should exist in the project root'
    spec = importlib.util.spec_from_file_location('diabetes_app', APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, 'app'), 'Expected a Flask app instance named app'
    assert hasattr(module, 'init_db'), 'Expected a database initialization function'
