"""Structured-output schemas for the agents (JSON Schema, enforced by vLLM guided decoding)."""

CHANNEL_DECISION = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["continue", "stop", "flag"]},
        "reason": {"type": "string", "maxLength": 240},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["action", "reason", "confidence"],
    "additionalProperties": False,
}

ROUND_PLAN = {
    "type": "object",
    "properties": {
        "protocols": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 96},
        "justification": {"type": "string", "maxLength": 600},
    },
    "required": ["protocols", "justification"],
    "additionalProperties": False,
}

CHECKPOINT_NOTE = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 600},
        "channels_of_concern": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["summary", "channels_of_concern"],
    "additionalProperties": False,
}
