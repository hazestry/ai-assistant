from collections import OrderedDict
import logging
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bot import AnswerCache, StageFormatter, make_answerer, process_vk_message, run_bot
from config import load_config
from vk_formatting import clean_vk_text, format_generation_result, split_vk_message


class FormattingTests(unittest.TestCase):
    def test_screenshot_link(self):
        self.assertEqual(clean_vk_text('Открой [https://timetable.magtu.ru/].'), 'Открой https://timetable.magtu.ru/.')

    def test_named_markdown_link(self):
        self.assertEqual(clean_vk_text('[Расписание](https://example.org/page?a=1&b=2#x)'), 'Расписание\nhttps://example.org/page?a=1&b=2#x')

    def test_parentheses_in_url(self):
        self.assertEqual(clean_vk_text('[Документ](https://example.org/file(1).pdf)'), 'Документ\nhttps://example.org/file(1).pdf')

    def test_no_corruption_of_url_underscores(self):
        text = '**Расписание**\nhttps://example.org/magtu_timetable_exams/'
        self.assertEqual(clean_vk_text(text), 'Расписание\nhttps://example.org/magtu_timetable_exams/')

    def test_sources_bounded_deduplicated_and_not_mutated(self):
        sources = [{'title': 'Материал', 'source': 'https://example.org/' + str(n)} for n in (1, 1, 2, 3)]
        result = {'raw_answer': 'Ответ', 'answer': 'Ответ\n\nИсточники:\nстарый список', 'sources': sources}
        rendered = format_generation_result(result)
        self.assertEqual(rendered.count('https://'), 2)
        self.assertNotIn('старый список', rendered)
        self.assertNotIn('https://example.org/3', rendered)
        self.assertEqual(len(sources), 4)

    def test_link_in_answer_is_not_repeated(self):
        url = 'https://example.org/'
        result = {'answer': 'Сервис ' + url, 'sources': [{'source': url}]}
        self.assertEqual(format_generation_result(result).count(url), 1)

    def test_explicit_source_does_not_add_other_retrieved_pages(self):
        result = {'answer':'Расписание https://timetable.magtu.ru/.','sources':[
            {'source':'https://example.org/unrelated'},
            {'source':'https://timetable.magtu.ru/'},
            {'source':'https://example.org/another'}]}
        rendered = format_generation_result(result)
        self.assertIn('https://timetable.magtu.ru/', rendered)
        self.assertNotIn('example.org', rendered)

    def test_old_answer_interface_sources_not_appended_twice(self):
        result = {'answer': 'Ответ\n\nИсточники:\nдлинный список', 'sources': [{'title':'Страница', 'source':'https://example.org/'}]}
        rendered = format_generation_result(result)
        self.assertNotIn('длинный список', rendered)
        self.assertEqual(rendered.count('Источники'), 1)

    def test_missing_structured_sources_keeps_original_answer(self):
        self.assertEqual(format_generation_result({'answer':'Нет подтверждённых сведений.'}), 'Нет подтверждённых сведений.')

    def test_empty_raw_answer_does_not_become_source_only_message(self):
        self.assertEqual(format_generation_result({'raw_answer':'', 'sources':[{'source':'https://example.org'}]}), '')

    def test_invalid_source_scheme_is_not_rendered(self):
        self.assertEqual(format_generation_result({'answer':'Ответ','sources':[{'source':'javascript:alert(1)'}]}), 'Ответ')

    def test_long_message_preserves_text_and_whole_links(self):
        url = 'https://example.org/' + 'x' * 35
        text = 'Текст ' * 8 + url + '\n' + 'Ещё текст ' * 10
        parts = split_vk_message(text, limit=60)
        self.assertEqual(''.join(parts), text)
        self.assertTrue(all(len(p) <= 60 for p in parts))
        self.assertEqual(sum(url in p for p in parts), 1)

    def test_single_url_exceeding_limit_is_not_damaged(self):
        with self.assertRaises(ValueError):
            split_vk_message('https://example.org/' + 'x'*100, limit=50)


class CacheTests(unittest.TestCase):
    def test_disabled_by_default(self):
        cache = AnswerCache()
        cache.put('вопрос', 'ответ')
        self.assertIsNone(cache.get('вопрос'))

    def test_exact_match_and_expiry(self):
        now = [1]
        cache = AnswerCache(ttl=10, clock=lambda: now[0])
        cache.put('Где библиотека?', 'Ответ')
        self.assertEqual(cache.get('Где библиотека?'), 'Ответ')
        self.assertIsNone(cache.get('А где библиотека?'))
        now[0] = 11
        self.assertIsNone(cache.get('Где библиотека?'))

    def test_capacity_is_bounded(self):
        cache = AnswerCache(ttl=100, capacity=2)
        cache.put('1','a');cache.put('2','b')
        cache.get('1');cache.put('3','c')
        self.assertIsNone(cache.get('2'))
        self.assertEqual(cache.get('1'),'a')

    def build_answerer(self, generate):
        hybrid = SimpleNamespace(initialize_hybrid=Mock(return_value=(None,None,[],None)), hybrid_search=Mock(return_value=[]))
        modules = {'hybrid_search':hybrid,'generation':SimpleNamespace(generate_answer=generate),'llm':SimpleNamespace(check_ollama=Mock())}
        with patch.dict('sys.modules', modules):
            answerer = make_answerer(cache_ttl=120)
        return answerer, hybrid

    def test_cache_hit_skips_retrieval_and_generation(self):
        generate = Mock(return_value={'answer':'Ответ','status':'answered','cacheable':True})
        answerer, hybrid = self.build_answerer(generate)
        self.assertEqual(answerer('вопрос'), answerer('вопрос'))
        generate.assert_called_once()
        hybrid.hybrid_search.assert_called_once()

    def test_model_answers_are_not_cached(self):
        generate = Mock(return_value={"answer": "Ответ модели", "status": "answered"})
        answerer, hybrid = self.build_answerer(generate)
        answerer("вопрос")
        answerer("вопрос")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(hybrid.hybrid_search.call_count, 2)

    def test_clarifications_are_not_cached(self):
        generate = Mock(return_value={'answer':'Уточните институт','status':'insufficient_context'})
        answerer, _ = self.build_answerer(generate)
        answerer('вопрос');answerer('вопрос')
        self.assertEqual(generate.call_count, 2)

    def test_errors_are_not_cached(self):
        generate = Mock(side_effect=[RuntimeError('test'), {'answer':'Ответ','status':'answered'}])
        answerer, _ = self.build_answerer(generate)
        with self.assertRaises(RuntimeError): answerer('вопрос')
        self.assertEqual(answerer('вопрос'),'Ответ')


class DeliveryTests(unittest.TestCase):
    def test_duplicate_event_sends_once(self):
        message = {'peer_id':1,'id':3,'text':'Вопрос'}
        answerer, send, delivered = Mock(return_value='Ответ'), Mock(return_value=4), OrderedDict()
        self.assertTrue(process_vk_message(message,answerer,send,delivered))
        self.assertFalse(process_vk_message(message,answerer,send,delivered))
        answerer.assert_called_once()
        send.assert_called_once_with(1,'Ответ')

    def test_other_dialog_with_same_id_is_processed(self):
        delivered = OrderedDict()
        send = Mock()
        for peer in (1,2):process_vk_message({'peer_id':peer,'id':1,'text':'Вопрос'},lambda q:'Ответ',send,delivered)
        self.assertEqual(send.call_count,2)

    def test_outgoing_message_is_ignored(self):
        answerer = Mock()
        self.assertFalse(process_vk_message({'peer_id':1,'id':2,'out':1},answerer,Mock(),OrderedDict()))
        answerer.assert_not_called()

    def test_failed_delivery_not_marked_complete(self):
        delivered = OrderedDict()
        with self.assertRaises(RuntimeError):
            process_vk_message({'peer_id':1,'id':2,'text':'Вопрос'},lambda q:'Ответ',Mock(side_effect=RuntimeError()),delivered)
        self.assertFalse(delivered)

    def test_zero_ids_do_not_suppress_distinct_messages(self):
        send,delivered = Mock(),OrderedDict()
        for _ in range(2):process_vk_message({'peer_id':1,'id':0,'text':'Вопрос'},lambda q:'Ответ',send,delivered)
        self.assertEqual(send.call_count,2)

    def test_log_formatter_exposes_latency(self):
        record = logging.LogRecord('bot',logging.INFO,'',0,'Готово',(),None)
        record.stage='completed';record.duration_ms=12.345
        rendered=StageFormatter('%(message)s').format(record)
        self.assertIn('duration_ms=12.35',rendered)

    def test_transport_retry_reuses_random_id(self):
        from vk_api.bot_longpoll import VkBotEventType
        vk = Mock()
        vk.messages.send.side_effect = [TimeoutError('test'), 7]
        event = SimpleNamespace(type=VkBotEventType.MESSAGE_NEW, object=SimpleNamespace(message={'peer_id':1,'id':2,'text':'Вопрос'}))
        def events():
            yield event
            raise KeyboardInterrupt()
        listener = Mock()
        listener.listen.side_effect = events
        session = Mock()
        session.get_api.return_value = vk
        config = SimpleNamespace(vk_token='test-only',vk_group_id=1)
        with patch('vk_api.VkApi',return_value=session), patch('vk_api.bot_longpoll.VkBotLongPoll',return_value=listener), patch('vk_api.utils.get_random_id',return_value=123), patch('bot.time.sleep'), self.assertLogs('bot',level='WARNING'):
            with self.assertRaises(KeyboardInterrupt):
                run_bot(config,lambda q:'Ответ')
        calls = vk.messages.send.call_args_list
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[0].kwargs['random_id'], calls[1].kwargs['random_id'])


class ConfigTests(unittest.TestCase):
    def test_negative_cache_ttl_is_rejected(self):
        with patch('config.load_dotenv'), patch.dict('os.environ',{'VK_TOKEN':'test','VK_GROUP_ID':'1','TOP_K':'5','ANSWER_CACHE_TTL':'-1'}):
            with self.assertRaises(ValueError):load_config()


if __name__ == '__main__':
    unittest.main()
