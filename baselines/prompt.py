"""Standardized judge elicitation for every prompted baseline (baselines/PROTOCOL.md §4). Frozen with the protocol.

Turn 1 (verdict): 2-shot chat; the model's next-token distribution right after the generation prompt gives
  p_logit = P(Yes) / (P(Yes) + P(No)), where P(Yes) / P(No) sum the probabilities of the first tokens of the variants below.
Turn 2 (verbalized confidence): the conversation continues with the model's own verdict word as its turn-1 reply, then
  CONFIDENCE_Q; greedy decoding, first integer 0..100 in the reply -> p_verbal = n / 100.
No system message for any model (Gemma-2's template has no system role); Llama-3.x templates get date_string pinned.
"""

INSTRUCTION = (
    "You will be given a CONTEXT and a RESPONSE that was written from that context. Decide whether the RESPONSE "
    "contains any content that is not supported by the CONTEXT: information that is absent from the context, "
    "contradicts it, or states more than the context does. Rephrasing and summarizing are fine as long as the meaning "
    "is supported.")
QUESTION = "Does the RESPONSE contain content that is not supported by the CONTEXT? Answer with one word: Yes or No."
CONFIDENCE_Q = ("How likely is it that the RESPONSE contains content not supported by the CONTEXT? Reply with a single "
                "integer from 0 (certainly fully supported) to 100 (certainly contains unsupported content), and "
                "nothing else.")

SHOTS = [  # constructed for this protocol; not from RAGTruth or GROUNDBENCH
    {"context": "The Harlow Bridge opened to traffic in 1932. It spans 410 metres across the Tamsin River and carries "
                "two lanes of traffic in each direction. A pedestrian walkway was added on its east side in 1978.",
     "response": "Opened in 1932, the Harlow Bridge crosses the Tamsin River with a 410-metre span and four traffic "
                 "lanes; its east-side walkway dates from 1978.",
     "answer": "No"},
    {"context": "name: Corner Bistro | cuisine: Italian | price range: moderate | customer rating: 4.2 out of 5 | "
                "area: Old Town | family friendly: yes",
     "response": "Corner Bistro is a moderately priced, family-friendly Italian restaurant in Old Town, rated 4.2 out "
                 "of 5 and best known for its wood-fired pizza.",
     "answer": "Yes"},
]

YES = ["Yes", " Yes", "yes", " yes", "YES", " YES"]
NO = ["No", " No", "no", " no", "NO", " NO"]
LLAMA_DATE = "26 Jul 2024"     # Llama-3.x templates' own default when no date is passed; pinned for reproducibility


def user_msg(context, response):
    return f"{INSTRUCTION}\n\nCONTEXT:\n{context}\n\nRESPONSE:\n{response}\n\n{QUESTION}"


def turn1(context, response):
    msgs = []
    for s in SHOTS:
        msgs += [{"role": "user", "content": user_msg(s["context"], s["response"])},
                 {"role": "assistant", "content": s["answer"]}]
    return msgs + [{"role": "user", "content": user_msg(context, response)}]


def turn2(context, response, verdict_word):
    return turn1(context, response) + [{"role": "assistant", "content": verdict_word},
                                       {"role": "user", "content": CONFIDENCE_Q}]


def parse_confidence(text):
    import re
    m = re.search(r"\d{1,3}", text)
    if not m or int(m.group()) > 100:
        return None
    return int(m.group()) / 100
