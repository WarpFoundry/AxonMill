"""Drive live cursor boundaries through the service and direct SDK."""
import json
import os
import subprocess

from .graph_group import serving, call


def check_resume(host, folder, prompt, ids, reference, *, capacity=35):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_POLICY="round-robin",
               MUXRT_MEASURE_WORKER_STEPS="1")
    env.pop("PYTHONPATH", None)
    deploy = folder/"deploy.json"
    sdk = [host, "stream", deploy, "--reuse"]
    # Same causal sequence, first split inside generation, then inside the prompt.
    # Exercise aligned pauses and prompt continuation inside a partially filled page.
    assert len(prompt) == 3 and len(ids) == 33
    jobs = [
        (dict(token_ids=prompt, max_new_tokens=14, more_generation=True),
         [dict(max_new_tokens=16), dict(max_new_tokens=3)],
         [dict(position=16, token_ids=ids[:14]), dict(position=32, token_ids=ids[:30])],
         ids, dict(max_new_tokens=capacity-16+1)),
        (dict(token_ids=prompt, max_new_tokens=14, more_generation=True, stream_delta=True),
         [dict(max_new_tokens=16), dict(max_new_tokens=3)],
         [dict(position=16, token_ids=ids[:14]), dict(position=32, token_ids=ids[14:30])],
         ids[30:], dict(max_new_tokens=capacity-16+1)),
        (dict(token_ids=prompt, max_new_tokens=1, more_generation=True, stream_delta=True),
         [dict(max_new_tokens=18), dict(max_new_tokens=14)],
         [dict(position=3, token_ids=ids[:1]), dict(position=21, token_ids=ids[1:19])],
         ids[19:], dict(max_new_tokens=capacity-3+1)),
        (dict(token_ids=prompt+ids[:13], max_new_tokens=2, more_prompt=True),
         [dict(token_ids=ids[13:29]), dict(token_ids=ids[29:31])],
         [dict(accepted_tokens=16), dict(accepted_tokens=32)],
         ids[31:], dict(token_ids=[-1])),
        (dict(token_ids=prompt+ids[:8], max_new_tokens=2, more_prompt=True),
         [dict(token_ids=ids[8:16]), dict(token_ids=ids[16:31])],
         [dict(accepted_tokens=11), dict(accepted_tokens=19)],
         ids[31:], dict(token_ids=[])),
    ]

    def verify(reply, expected, job):
        assert reply.get("ok") == {"token_ids": expected}, str(reply)[:400]
        steps = [row for row in reply["trace"] if row["phase"] in ("prefill", "decode")]
        ops = [row["resources"]["operators"] for row in steps]
        assert [op for step in ops for op in step if "logits" in op] == reference
        widths = {3: [3], 16: [16, 16, 2], 11: [11, 5, 3, 13, 2]}[len(job["input"]["token_ids"])]
        decode = 35-sum(widths)
        assert [s["phase"] for s in steps] == ["prefill"]*len(widths)+["decode"]*decode
        assert [step[0]["rows"] for step in ops] == widths+[1]*decode
        position = 0
        for step in ops:
            position += step[0]["rows"]
            assert max(op.get("rhs_pages", 0) for op in step) == (position+15)//16

    def exchanges():
        for request, chunks, updates, expected, invalid in jobs:
            job = dict(id="live", model="graph", task="forward", trace=True,
                       input=dict(request, trace_logits=True))
            inputs = [dict(sequence=i, end=i == len(chunks)-1, data=x) for i, x in enumerate(chunks)]
            yield job, inputs, updates, expected, invalid

    with serving(host.resolve(), deploy, env=env) as (sock, _):
        # Only one session is admitted. A subsequent completion requires the
        # cancelled cursor to have released its reservation.
        parked = dict(id="drop", model="graph", task="forward", input=jobs[0][0])
        assert call(sock, parked, timeout=15)["await_input"]
        assert call(sock, dict(cancel="drop"))["cancel_requested"]
        assert "error" in call(sock, dict(append_input="drop", chunk=dict(
            sequence=0, end=True, data=dict(max_new_tokens=1))))
        for job, inputs, updates, expected, invalid in exchanges():
            reply = call(sock, job, timeout=15)
            for i, chunk in enumerate(inputs):
                assert reply.get("partial") == updates[i] and reply["next_sequence"] == i, str(reply)[:400]
                if i == 0:
                    bad = call(sock, dict(append_input="live", chunk=dict(chunk, sequence=1)))
                    assert "error" in bad, bad
                    bad = call(sock, dict(append_input="live", chunk=dict(chunk, data=invalid)))
                    assert "error" in bad and bad.get("next_sequence") == 0, bad
                reply = call(sock, dict(append_input="live", chunk=chunk))
            verify(reply, expected, job)
    for job, inputs, updates, expected, _ in exchanges():
        lines = "".join(json.dumps(x)+"\n" for x in [job, *inputs])
        out = subprocess.check_output(sdk, input=lines, env=env, text=True, timeout=60)
        rows = list(map(json.loads, out.splitlines()))
        assert [r["partial"] for r in rows[:-1]] == updates
        verify(rows[-1], expected, job)

    # Untraced direct requests may combine each chunk and up to 16 turns.
    # Every client boundary must survive, even in a reused session.
    plain = dict(env)
    plain.pop("MUXRT_MEASURE_WORKER_STEPS")
    messages, replies = [], []
    for job, inputs, updates, expected, _ in exchanges():
        job.pop("trace")
        job["input"].pop("trace_logits")
        messages.extend([job, *inputs])
        replies.extend(dict(partial=update) for update in updates)
        replies.append(dict(ok=dict(token_ids=expected)))
    lines = "".join(json.dumps(x)+"\n" for x in messages)
    out = subprocess.check_output([*sdk, "--turns", "16"], input=lines, env=plain, text=True, timeout=60)
    assert list(map(json.loads, out.splitlines())) == replies
