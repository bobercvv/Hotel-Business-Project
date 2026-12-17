"""Install and run the local demo with Python 3.13 (standard library only)."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUIREMENTS = ROOT / "requirements_forecast.txt"
HOST = "127.0.0.1"


def run(*args):
    subprocess.run([str(PYTHON), "-E", "-s", "-X", "utf8", *args], cwd=ROOT, check=True)


def installed(path=REQUIREMENTS):
    # Both application requirement files contain exact pins and local includes.
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    for raw in data.decode(encoding).splitlines():
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            if not installed(path.parent / line[3:].strip()):
                return False
            continue
        name, sep, version = line.partition("==")
        if not sep:
            return False
        try:
            if importlib.metadata.version(name) != version:
                return False
        except importlib.metadata.PackageNotFoundError:
            return False
    return True


def prepare():
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Нужен Python 3.13. Проверьте команду py -3.13 --version.")
    if sys.prefix == sys.base_prefix and Path(sys.executable).parent.parent == ENV:
        raise RuntimeError("Некорректная .venv. Сохраните её под другим именем и повторите запуск.")
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != ENV.resolve():
        if not ENV.exists():
            print("Создаю .venv для проекта…", flush=True)
            subprocess.run([sys.executable, "-I", "-m", "venv", str(ENV)], check=True)
        if not PYTHON.is_file() or not (ENV / "pyvenv.cfg").is_file():
            raise RuntimeError("Неполная .venv. Сохраните её под другим именем и повторите запуск.")
        # Verify the environment before re-entering this script, even for moved venvs.
        run("-c", "import sys; from pathlib import Path; "
            "assert sys.prefix != sys.base_prefix and Path(sys.prefix).resolve() == Path('.venv').resolve() "
            "and sys.version_info[:2] == (3, 13), 'Invalid .venv: expected Python 3.13'")
        run(str(Path(__file__).resolve()), *sys.argv[1:])
        return False

    if not installed():
        print("Устанавливаю зависимости приложения в .venv. Нужен интернет.", flush=True)
        run("-m", "pip", "--isolated", "install", "--disable-pip-version-check",
            "-r", str(REQUIREMENTS))
    else:
        print("Зависимости приложения уже установлены.", flush=True)
    run("-m", "pip", "check")
    run("tests/verify_demo.py")
    return True


def open_when_ready(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(60):
        try:
            with opener.open(url + "/_stcore/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description="Гостиничная аналитика")
    parser.add_argument("command", choices=["setup", "test", "run"])
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--headless", action="store_true", help="Не открывать браузер")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Допустимый порт от 1 до 65535.")
    os.chdir(ROOT)
    if not prepare():
        return
    if args.command == "test":
        run("-m", "compileall", "-q", "src", "dashboard", "tests")
        run("-m", "unittest", "discover", "-s", "tests", "-v")
    elif args.command == "run":
        with socket.socket() as sock:
            try:
                sock.bind((HOST, args.port))
            except OSError as exc:
                raise RuntimeError(f"Порт {args.port} недоступен. Укажите другой через --port.") from exc
        url = f"http://{HOST}:{args.port}"
        print(f"Дашборд {url}   Остановка Ctrl+C", flush=True)
        if not args.headless:
            threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
        run("-m", "streamlit", "run", "dashboard/app.py", "--server.headless=true",
            f"--server.address={HOST}", f"--server.port={args.port}")
    else:
        print("Установка проверена. Запустите run.bat или manage.py run.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, RuntimeError) as error:
        sys.exit(f"Ошибка запуска. {error}")
