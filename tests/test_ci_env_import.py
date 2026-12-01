"""Regression test ensuring test & app modules import cleanly without a .env file when DATABASE_URL is supplied."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"


class TestCIEnvironmentImport(unittest.TestCase):
    def test_modules_import_without_dotenv_when_database_url_is_supplied(self):
        with tempfile.TemporaryDirectory() as empty_cwd:
            env = {
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": f"{PROJECT_ROOT}:{BACKEND_DIR}",
                "DATABASE_URL": "postgresql+psycopg://ci_user:ci_pass@localhost:5433/ci_db",
                "REDIS_URL": "redis://localhost:6379/0",
                "SKIP_MODEL_WARMUP": "1",
            }
            script = (
                "import app.database.connection as conn; "
                "import app.main; "
                "import tests.test_pipeline_reliability; "
                "import tests.test_retrieval; "
                "import tests.test_worker; "
                "assert conn.DATABASE_URL.startswith('postgresql+psycopg://ci_user:')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=empty_cwd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Import failed without .env (rc={proc.returncode}):\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
