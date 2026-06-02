import sys

# Some route tests install module-level DB stubs during collection; webhook_manager
# needs the real database shim so import-star does not see a MagicMock __all__.
_core_db = sys.modules.get("core.database")
if _core_db is not None and not getattr(_core_db, "__dict__", {}).get("__file__"):
    sys.modules.pop("core.database", None)
    _core_pkg = sys.modules.get("core")
    if _core_pkg is not None and hasattr(_core_pkg, "database"):
        delattr(_core_pkg, "database")

for _name in ("src.database", "src.webhook_manager"):
    sys.modules.pop(_name, None)

import pytest
from src.webhook_manager import validate_webhook_url


def test_webhook_url_ssrf_mitigation():
    # SSRF bypasses that must be rejected, including IPv6 unspecified and
    # IPv4-mapped IPv6 (loopback + cloud metadata).
    private_urls = [
        "http://[::]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://127.0.0.1/",
        "http://0.0.0.0/",
    ]
    for url in private_urls:
        with pytest.raises(ValueError) as exc:
            validate_webhook_url(url)
        assert "private/internal addresses" in str(exc.value)

    # A clearly public IP literal must still be accepted.
    public_url = "http://93.184.216.34/"
    assert validate_webhook_url(public_url) == public_url
