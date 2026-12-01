"""Decision Index 0.2.1 RAGTruth (benchmark 59) request builder, verbatim from apolinario/decision-index
(see research/RAGTRUTH_PROTOCOL.md §1.3). Rows carry {pair_id, prompt, response}. Prediction: P(true) >= 0.5."""
RAGTRUTH_INSTRUCTIONS = "The response contains content that is not supported by the context in the prompt."
RAGTRUTH_CRITERIA = {"true": "The response contains content that is not supported by the context in the prompt.",
                     "false": "All content of the response is supported by the context in the prompt."}


def build_request(c):
    return {"model": "clef", "state": {"prompt": c["prompt"], "response": c["response"]},
            "questions": {"q": dict(type="noul", instructions=RAGTRUTH_INSTRUCTIONS, criteria=RAGTRUTH_CRITERIA)}}
