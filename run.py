"""Entry point untuk menjalankan website PolaLab (OCR & Steganografi LSB)."""

import os
import webbrowser
from threading import Timer

from backend.main import app


def open_browser(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    host = "127.0.0.1"
    port = int(os.environ.get("PORT", "8000"))
    url = f"http://{host}:{port}"
    print("=" * 56)
    print("  PolaLab — Sistem OCR (SVM & KNN) & Steganografi LSB")
    print(f"  Buka di browser: {url}")
    print("  Tekan Ctrl+C untuk menghentikan server.")
    print("=" * 56)
    if os.environ.get("NO_BROWSER") != "1":
        Timer(1.0, open_browser, args=[url]).start()
    app.run(host=host, port=port, debug=False, threaded=True)
