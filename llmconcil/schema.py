"""The exact structured-analysis schema the judge must return.

Mirrors OpenRouter Fusion's output shape: the judge does NOT merge the panel's
answers. It returns a structured comparison that the *calling* model (Claude
Code) uses to write the final answer.
"""

# JSON Schema handed to the judge via response_format={"type": "json_schema", ...}.
ANALYSIS_JSON_SCHEMA = {
    "name": "fusion_analysis",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "consensus": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Points all or most panel models agree on (higher confidence).",
            },
            "contradictions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "topic": {"type": "string"},
                        "stances": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "model": {"type": "string"},
                                    "stance": {"type": "string"},
                                },
                                "required": ["model", "stance"],
                            },
                        },
                    },
                    "required": ["topic", "stances"],
                },
                "description": "Points where models disagree, with each model's stance.",
            },
            "partial_coverage": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "models": {"type": "array", "items": {"type": "string"}},
                        "point": {"type": "string"},
                    },
                    "required": ["models", "point"],
                },
                "description": "Points only some models addressed.",
            },
            "unique_insights": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "model": {"type": "string"},
                        "insight": {"type": "string"},
                    },
                    "required": ["model", "insight"],
                },
                "description": "Valuable points raised by a single model.",
            },
            "blind_spots": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Relevant aspects no model addressed.",
            },
        },
        "required": [
            "consensus",
            "contradictions",
            "partial_coverage",
            "unique_insights",
            "blind_spots",
        ],
    },
}

EMPTY_ANALYSIS = {
    "consensus": [],
    "contradictions": [],
    "partial_coverage": [],
    "unique_insights": [],
    "blind_spots": [],
}
