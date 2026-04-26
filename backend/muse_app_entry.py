"""Entry point for the bundled desktop backend.

Runs DB migrations (idempotent) then starts the Django dev server on
127.0.0.1:8000. Used only by the PyInstaller-bundled binary; web / Docker
deployments continue to use ``manage.py``.
"""
import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "muse_backend.settings")
    from django.core.management import execute_from_command_line

    host_port = os.environ.get("MUSE_BIND", "127.0.0.1:8000")

    try:
        execute_from_command_line(
            ["muse-backend", "migrate", "--run-syncdb", "--noinput"]
        )
    except SystemExit as exc:
        if exc.code not in (0, None):
            sys.stderr.write(f"migrate exited with {exc.code}\n")

    execute_from_command_line(
        ["muse-backend", "runserver", host_port, "--noreload"]
    )


if __name__ == "__main__":
    main()
