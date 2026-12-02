"""Root conftest: pytest loads it before tests/conftest.py imports the server.

A test run would otherwise start Sentry with whatever SENTRY_DSN the shell holds, often another
app's, and report its deliberate failures as real ones. SENTRY_IN_TESTS=1 keeps the DSN.

Do not detect tests with ``"pytest" in sys.modules`` in the server instead: pytest is a runtime
dependency, and transformer_lens imports it, so that check is also true in production.
"""

import os

if os.getenv("SENTRY_IN_TESTS") != "1":
    os.environ.pop("SENTRY_DSN", None)
