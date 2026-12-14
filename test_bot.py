import unittest
from bot import handle_message, WELCOME, UNAVAILABLE

class BotTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(handle_message(" ", lambda _: self.fail("RAG called")), WELCOME)

    def test_start(self):
        self.assertEqual(handle_message("/start", lambda _: self.fail("RAG called")), WELCOME)

    def test_answer(self):
        self.assertEqual(handle_message("  Где библиотека?  ", lambda q: q), "Где библиотека?")

    def test_empty_answer(self):
        self.assertEqual(handle_message("Вопрос", lambda _: ""), UNAVAILABLE)

    def test_error(self):
        def fail(_):
            raise RuntimeError("test")
        with self.assertLogs("bot", level="ERROR"):
            self.assertEqual(handle_message("Вопрос", fail), UNAVAILABLE)

if __name__ == "__main__":
    unittest.main()
