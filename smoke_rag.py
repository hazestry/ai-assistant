"""Run the real local search and Ollama model without opening VK."""
import argparse
import json
import time
from bot import make_answerer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+", help="One or more quoted questions")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    answer = make_answerer(top_k=args.top_k)
    for question in args.question:
        start = time.perf_counter()
        result = answer(question)
        print(json.dumps({"question": question, "answer": result,
                          "seconds": round(time.perf_counter() - start, 2)},
                         ensure_ascii=False))
