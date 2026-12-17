"""Offline checks for the local installer and dashboard launcher."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import manage


class LauncherTests(unittest.TestCase):
    def test_nested_files_and_version_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requirements = root / "requirements.txt"
            requirements.write_text("demo==1.0\n", encoding="utf-16")
            entry = root / "app.txt"
            entry.write_text("-r requirements.txt\napp==1.0 # pin\n", encoding="utf-8-sig")
            with patch.object(manage.importlib.metadata, "version", return_value="1.0"):
                self.assertTrue(manage.installed(entry))
                requirements.write_text("demo==2.0\n", encoding="utf-8")
                self.assertFalse(manage.installed(entry))

    def test_missing_package(self):
        with patch.object(manage.importlib.metadata, "version",
                          side_effect=manage.importlib.metadata.PackageNotFoundError):
            self.assertFalse(manage.installed())

    def test_occupied_port_stops_before_server(self):
        with manage.socket.socket() as sock:
            sock.bind((manage.HOST, 0))
            sock.listen()
            args = ["manage.py", "run", "--headless", "--port", str(sock.getsockname()[1])]
            with patch.object(sys, "argv", args), patch.object(manage, "prepare", return_value=True), \
                    patch.object(manage, "run") as run, patch.object(manage.os, "chdir"):
                with self.assertRaisesRegex(RuntimeError, "Порт"):
                    manage.main()
                run.assert_not_called()

    def test_local_headless_launch(self):
        args = ["manage.py", "run", "--headless", "--port", "8529"]
        with patch.object(sys, "argv", args), patch.object(manage, "prepare", return_value=True), \
                patch.object(manage, "run") as run, patch.object(manage.socket, "socket"), \
                patch.object(manage.threading, "Thread") as thread, patch.object(manage.os, "chdir"):
            manage.main()
            thread.assert_not_called()
            self.assertIn("--server.address=127.0.0.1", run.call_args.args)
            self.assertIn("--server.port=8529", run.call_args.args)

    def test_browser_waits_for_healthy_server(self):
        url = "http://127.0.0.1:8501"
        with patch.object(manage.urllib.request, "build_opener") as build, \
                patch.object(manage.time, "sleep"), patch.object(manage.webbrowser, "open") as launch:
            request = build.return_value.open
            response = request.return_value
            response.__enter__.return_value.status = 200
            request.side_effect = [ConnectionRefusedError(), response]
            manage.open_when_ready(url)
            self.assertEqual(request.call_count, 2)
            launch.assert_called_once_with(url)
