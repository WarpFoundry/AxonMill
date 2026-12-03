"""Exercise ordinary and speculative chat through the normal MuxRT service endpoint."""
import argparse
import json
from pathlib import Path
from axonmill.measure import endpoints, exchange


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "binary", "worker", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", default="lookup")
    args = parser.parse_args()
    name = json.loads((args.package / "muxrt_model.json").read_text())["model"]
    request = dict(task="chat", model=name, input=dict(messages=[
        dict(role="user", content="Which planet is known as the Red Planet?"),
        dict(role="assistant", content="Mars."),
        dict(role="user", content="Repeat the planet name only."),
    ], max_tokens=24, temperature=0, chat_template_kwargs=dict(enable_thinking=False)))
    results = {}
    for profile in ("ar", args.profile):
        dest = args.output / profile
        dest.mkdir(parents=True)
        with endpoints(args.binary, [args.package], args.worker, args.cache, dest, 1024,
                       native=True, profile=profile) as sock:
            output = exchange(sock, dict(request, id=profile))["ok"]
            if not output["token_ids"] or not output["text"].strip():
                raise ValueError("empty chat response")
            if profile == args.profile and output["verification_steps"] < 1:
                raise ValueError("the speculative verifier did not run")
            results[profile] = output
    result = dict(model=name, input=request["input"], outputs=results,
                  exact=results["ar"]["token_ids"] == results[args.profile]["token_ids"])
    (args.output / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
