"""Confidence-based sorting policy (POL1). Invalid predictions are technical errors."""


def decide(top1: str, confidence: float, metadata: dict) -> dict[str, str]:
    threshold = metadata["threshold"]
    if top1 not in metadata["class_order"] or not top1.startswith(("Fresh", "Rotten")):
        raise ValueError("Invalid top-1 class")
    if not 0 <= confidence <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid confidence or threshold")
    if confidence < threshold:
        return {"class": "unknown", "decision": "UNKNOWN", "target_bin": "B"}
    fresh = top1.startswith("Fresh")
    return {"class": top1, "decision": "OK" if fresh else "BAD",
            "target_bin": "A" if fresh else "C"}
