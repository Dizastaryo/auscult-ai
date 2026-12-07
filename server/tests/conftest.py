import os
import tempfile

# every test app gets its own throwaway database unless a test passes settings itself
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="auscult-test-")
os.environ["AUSCULT_NO_ENV_FILE"] = "1"        # never the real .env (and its Claude key) in tests
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.setdefault("HEARTAPI_OPTIMIZE", "0")       # compiling every test app's networks only costs time; test_api checks it once
