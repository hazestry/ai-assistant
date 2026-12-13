# ╨Я╨╛╨╗╨╜╨╛╤В╨░ ╨┐╨╛╨╕╤Б╨║╨░
def recall_at_k(retrieved_ids, relevant_ids, k):

    # ╨Э╨░╤Е╨╛╨┤╨╕╨╝ ╨╛╨▒╤Й╨╕╨╡ ╤Н╨╗╨╡╨╝╨╡╨╜╤В╤Л ╨┤╨▓╤Г╤Е ╨╝╨╜╨╛╨╢╨╡╤Б╤В╨▓
    found = set(retrieved_ids[:k]) & set(relevant_ids)

    # ╨Х╤Б╨╗╨╕ ╤А╨╡╨╗╨╡╨▓╨░╨╜╤В╨╜╤Л╤Е ╤З╨░╨╜╨║╨╛╨▓ ╨╜╨╡╤В, ╨╝╨╡╤В╤А╨╕╨║╨░ ╨╜╨╡ ╤А╨░╤Б╤Б╤З╨╕╤В╤Л╨▓╨░╨╡╤В╤Б╤П
    if not relevant_ids:
        return None

    return len(found) / len(set(relevant_ids))


# ╨в╨╛╤З╨╜╨╛╤Б╤В╤М ╨┐╨╛╨╕╤Б╨║╨░
def precision_at_k(retrieved_ids, relevant_ids, k):

    found = set(retrieved_ids[:k]) & set(relevant_ids)

    return len(found) / k


# ╨Ю╨▒╤А╨░╤В╨╜╤Л╨╣ ╤А╨░╨╜╨│ ╨┐╨╡╤А╨▓╨╛╨│╨╛ ╤А╨╡╨╗╨╡╨▓╨░╨╜╤В╨╜╨╛╨│╨╛ ╤З╨░╨╜╨║╨░
def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# ╨Э╨░╨╗╨╕╤З╨╕╨╡ ╤Е╨╛╤В╤П ╨▒╤Л ╨╛╨┤╨╜╨╛╨│╨╛ ╤А╨╡╨╗╨╡╨▓╨░╨╜╤В╨╜╨╛╨│╨╛ ╤З╨░╨╜╨║╨░
def hit_at_k(retrieved_ids, relevant_ids, k):

    found = set(retrieved_ids[:k]) & set(relevant_ids)

    return int(bool(found))


# ╨Я╤А╨╛╨▓╨╡╤А╨║╨░ ╤А╨░╨▒╨╛╤В╤Л ╨╝╨╡╤В╤А╨╕╨║
if __name__ == "__main__":

    relevant_ids = ["A", "B", "C"]
    retrieved_ids = ["D", "A", "E", "B", "F"]

    k = 5

    print("Recall@5:", round(
        recall_at_k(retrieved_ids, relevant_ids, k), 4))

    print("Precision@5:", round(
        precision_at_k(retrieved_ids, relevant_ids, k), 4))

    print("Reciprocal Rank:", reciprocal_rank(
        retrieved_ids, relevant_ids))

    print("Hit@5:", hit_at_k(
        retrieved_ids, relevant_ids, k))
