"""Ordered, untimed prompt identities shared by the optimizer and offline collector."""


def step_count(count):
    if type(count) is not int or count < 1:
        raise ValueError("check_steps must be a positive integer")
    return count


def steps(case):
    return step_count(case.get("check_steps", 1))


def identities(cases, digest):
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a nonempty prompt check")
    rows = []
    seen = set()
    for case in cases:
        if (not isinstance(case, dict) or set(case) - {"token_ids", "check_steps"}
                or not isinstance(case.get("token_ids"), list) or not case["token_ids"]
                or any(type(i) is not int or i < 0 for i in case["token_ids"])):
            raise ValueError("invalid check prompt")
        key = digest({"token_ids": case["token_ids"]})
        if key in seen:
            raise ValueError("expected independent check prompts")
        seen.add(key)
        rows.append(dict(prompt=key, steps=steps(case)))
    if any(row["steps"] > 1 for row in rows):
        return rows
    return [row["prompt"] for row in rows]


def schema(rows):
    return "decoder-replay-v4" if isinstance(rows[0], dict) else "decoder-replay-v3"
