import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import codespaces, run_isolated_bot


class CodespacesTests(unittest.TestCase):
    def test_existing_ollama_is_not_started_or_stopped(self):
        with patch.object(codespaces, "ollama_available", return_value=True), patch.object(codespaces.subprocess, "Popen") as popen:
            with codespaces.ollama_server({}):
                pass
            popen.assert_not_called()

    def test_owned_ollama_is_stopped_after_body_failure(self):
        child = Mock()
        child.poll.return_value = None
        with tempfile.TemporaryDirectory() as directory, patch.object(codespaces, "CACHE", Path(directory)), patch.object(codespaces, "ollama_available", side_effect=[False, True]), patch.object(codespaces.subprocess, "Popen", return_value=child):
            with self.assertRaisesRegex(RuntimeError, "test body"):
                with codespaces.ollama_server({}):
                    raise RuntimeError("test body")
        child.terminate.assert_called_once()

    def test_slow_shutdown_is_killed(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("test", 15), 0]
        codespaces.terminate(child)
        child.kill.assert_called_once()

    def test_exited_process_is_not_signalled(self):
        child = Mock()
        child.poll.return_value = 0
        codespaces.terminate(child)
        child.terminate.assert_not_called()
        child.kill.assert_not_called()

    def test_unrelated_pid_is_not_stopped(self):
        with patch.object(Path, "read_text", return_value=json.dumps({"pid": 123})), patch.object(Path, "read_bytes", return_value=b"python\x00unrelated.py\x00start\x00"):
            self.assertIsNone(codespaces.running_pid())

    def test_only_exact_manager_start_is_recognised(self):
        data = b"python\0" + str(Path(codespaces.__file__).resolve()).encode() + b"\0start\0"
        with patch.object(Path, "read_text", return_value=json.dumps({"pid": 123})), patch.object(Path, "read_bytes", return_value=data):
            self.assertEqual(codespaces.running_pid(), 123)

    def test_bad_state_is_ignored(self):
        with patch.object(Path, "read_text", return_value="broken json"):
            self.assertIsNone(codespaces.running_pid())

    def test_configuration_preserves_secret_and_user_parameters(self):
        with patch.dict(codespaces.os.environ, {"VK_TOKEN": "test-only", "TOP_K": "3"}):
            env = codespaces.environment()
        self.assertEqual(env["VK_TOKEN"], "test-only")
        self.assertEqual(env["TOP_K"], "3")
        self.assertEqual(env["GENERATION_REF"], codespaces.GENERATION_REVISION)
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11434")

    def test_generation_export_is_pinned_and_outside_source_root(self):
        revision = "a" * 40
        def git_output(args, **kwargs):
            if args[1] == "rev-parse":
                self.assertEqual(args[-1], "chosen-ref^{commit}")
                return revision.encode()
            return b"# test fixture\n"
        with tempfile.TemporaryDirectory() as directory, patch.dict(codespaces.os.environ, {"GENERATION_REF": "chosen-ref", "ISOLATED_CACHE_DIR": directory}), patch.object(run_isolated_bot.subprocess, "check_output", side_effect=git_output):
            destination, actual = run_isolated_bot.prepare_generation()
            self.assertEqual(actual, revision)
            self.assertEqual(destination.parent, Path(directory))
            self.assertEqual((destination / "generation.py").read_bytes(), b"# test fixture\n")
            self.assertTrue((destination / "prompts/system_prompt.txt").exists())


if __name__ == "__main__":
    unittest.main()
