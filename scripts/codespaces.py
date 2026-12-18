"""Управление тестовым VK-ботом в GitHub Codespaces."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".codespaces-cache"
VENV = ROOT / ".venv-codespaces"
PYTHON = VENV / "bin" / "python"
STATE = CACHE / "running.json"
GENERATION_REVISION = "c29153c52a6d18dc87e2eab200993a3cc038f67a"


def environment():
    env = os.environ.copy()
    env.update({
        "HF_HOME": str(CACHE / "huggingface"),
        "OLLAMA_MODELS": str(CACHE / "ollama"),
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "ISOLATED_CACHE_DIR": str(CACHE / "generation"),
        "GENERATION_REF": GENERATION_REVISION,
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    defaults = {
        "VK_GROUP_ID": "244038318", "TOP_K": "5",
        "MIN_RELEVANCE_SCORE": "0.35", "OLLAMA_MODEL": "qwen2.5:3b",
        "OLLAMA_TIMEOUT": "180", "OLLAMA_TEMPERATURE": "0.1",
        "OLLAMA_NUM_PREDICT": "500", "OLLAMA_NUM_CTX": "4096",
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    return env


def run(args, env=None):
    subprocess.run([str(x) for x in args], cwd=ROOT, env=env, check=True)


def ollama_available():
    # Local API should not go through HTTP proxies configured by the host.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:11434/api/tags", timeout=2) as response:
            return isinstance(json.load(response).get("models"), list)
    except (OSError, ValueError, urllib.error.URLError):
        return False


def terminate(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


@contextlib.contextmanager
def ollama_server(env):
    owned = None
    log = None
    try:
        if not ollama_available():
            log = (CACHE / "ollama.log").open("ab")
            owned = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log)
            for _ in range(60):
                if owned.poll() is not None:
                    raise RuntimeError("Ollama не запустилась. Журнал .codespaces-cache/ollama.log")
                if ollama_available():
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Ollama не ответила за минуту")
        yield
    finally:
        terminate(owned)
        if log:
            log.close()


@contextlib.contextmanager
def session_lock():
    import fcntl
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("В этом окружении уже выполняется setup или start") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def setup():
    with session_lock():
        env = environment()
        if not PYTHON.exists():
            run([sys.executable, "-m", "venv", VENV])
        # CPU-сборка не загружает Python-пакеты CUDA в ограниченное хранилище.
        run([PYTHON, "-m", "pip", "install", "--no-cache-dir", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
        run([PYTHON, "-m", "pip", "install", "--no-cache-dir", "-r", ".devcontainer/requirements.txt"])
        run([PYTHON, "-m", "pip", "check"])
        run(["git", "fetch", "origin", "neanya"])
        run(["git", "cat-file", "-e", GENERATION_REVISION + "^{commit}"])
        with ollama_server(env):
            run(["ollama", "pull", env["OLLAMA_MODEL"]], env=env)
        download_env = dict(env, HF_HUB_OFFLINE="0")
        run([PYTHON, "-c", "from embeddings import load_model; load_model(); print('Embeddings cached')"], env=download_env)
        print("Подготовка завершена. Для запуска выполните python scripts/codespaces.py start", flush=True)
        print("Окружение продолжает расходовать лимит, пока не выбрано Stop codespace.", flush=True)


def running_pid():
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        pid = int(state["pid"])
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        script = str(Path(__file__).resolve()).encode()
        if pid > 1 and script in args and b"start" in args:
            return pid
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def start():
    if not PYTHON.exists():
        raise RuntimeError("Сначала выполните python scripts/codespaces.py setup")
    with session_lock():
        env = environment()
        # Config from local .env is supported without copying secrets into scripts.
        from dotenv import dotenv_values
        token = env.get("VK_TOKEN") or dotenv_values(ROOT / ".env").get("VK_TOKEN")
        if not token or not token.strip():
            raise RuntimeError("Добавьте VK_TOKEN в Codespaces secrets и перезапустите окружение")
        STATE.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        child = None
        try:
            with ollama_server(env):
                print("Бот запускается без таймера. Остановка Ctrl+C. Затем Stop codespace.", flush=True)
                child = subprocess.Popen([str(PYTHON), "-u", str(ROOT / "scripts/run_isolated_bot.py")], cwd=ROOT, env=env)
                code = child.wait()
                if code:
                    raise RuntimeError("Процесс бота завершился с ошибкой. См. журнал выше.")
        finally:
            terminate(child)
            STATE.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("help", "setup", "start", "stop", "status"))
    args = parser.parse_args()
    if args.command == "help":
        print("Один раз: python scripts/codespaces.py setup")
        print("Запуск: python scripts/codespaces.py start")
        print("Проверка: python scripts/codespaces.py status")
        print("Остановка: Ctrl+C или python scripts/codespaces.py stop")
        print("После теста обязательно Stop codespace на https://github.com/codespaces")
        return
    if sys.platform != "linux" or os.getenv("CODESPACES") != "true":
        raise RuntimeError("Эти команды предназначены для GitHub Codespaces")
    if args.command == "start" and Path(sys.prefix) != VENV:
        if not PYTHON.exists():
            raise RuntimeError("Сначала выполните python scripts/codespaces.py setup")
        os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), "start"])
    if args.command == "setup":
        setup()
    elif args.command == "start":
        start()
    elif args.command == "status":
        print("Бот запущен" if running_pid() else "Бот не запущен")
        print("Даже без бота активное окружение расходует вычислительный лимит.")
    elif args.command == "stop":
        pid = running_pid()
        if pid:
            os.kill(pid, signal.SIGINT)
            print("Остановка запрошена. Дождитесь завершения и выберите Stop codespace.")
        else:
            print("Бот не запущен. Выберите Stop codespace, чтобы остановить расход CPU-часов.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nБот остановлен. Теперь выберите Stop codespace.")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
