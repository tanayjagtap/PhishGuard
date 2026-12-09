"""Production WSGI entry point for PhishGuard.

Linux / Render / Railway / Docker:
    gunicorn wsgi:app --bind 0.0.0.0:5000 --workers 2 --timeout 60

Windows (Waitress):
    waitress-serve --listen=127.0.0.1:5000 wsgi:app
"""

from src.web.app import create_app


app = create_app()
