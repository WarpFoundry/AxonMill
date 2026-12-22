"""Evaluate a trusted exported graph from observed residuals, without rerunning its prefix."""
import torch

from .hybrid_plan import from_export, lower, require


class ResidualReplay:
    def __init__(self, program, plan, weights):
        model, exported = from_export(program)
        require(lower(model, exported) == plan and exported.keys() == weights.keys(),
                "different graph or tensor bindings")
        for name, param in exported.items():
            native = weights[name]
            require(param.dtype == native.dtype and param.shape == native.shape and
                    torch.equal(param.view(torch.uint8), native.cpu().view(torch.uint8)),
                    f"different parameter {name}")
        self.module = program.graph_module
        ids, = program.graph_signature.user_inputs
        tokens = next(n for n in program.graph.nodes if n.name == ids)
        self.fixed = isinstance(tokens.meta["val"].shape[0], int)
        self.parameters = {n: weights[n.name] for n in program.graph.nodes
                           if n.op == "placeholder" and n.name in weights}
        self.hidden = plan["dimensions"]["hidden_size"]
        self.capacity = plan["dimensions"]["max_position_embeddings"]
        self.cuts = {}
        for node in program.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.axonmill.unit_rms.default:
                value, scale, _ = node.args
                self.cuts[scale.name] = value
        roles = [b[k] for b in plan["blocks"] for k in ("input", "post")] + [plan["norm"]]
        require(set(roles) == self.cuts.keys(), "missing residual boundary")

    @torch.no_grad()
    def __call__(self, name, residual):
        require(residual.ndim == 2 and residual.shape[1] == self.hidden and
                (not self.fixed or len(residual) == self.capacity) and
                0 < len(residual) <= self.capacity and residual.dtype == torch.bfloat16,
                "invalid residual shape or precision")
        cut = self.cuts[name]
        # Follow output dependencies up to the cut. The residual must be the
        # only runtime input. Weight placeholders are already bound above.
        needed = set()
        stack = [next(n for n in self.module.graph.nodes if n.op == "output")]
        while stack:
            node = stack.pop()
            if node in needed or node is cut:
                continue
            require(node.op != "placeholder" or node in self.parameters, "unresolved suffix input")
            needed.add(node)
            stack.extend(node.all_input_nodes)
        env = {node: None for node in self.module.graph.nodes if node not in needed}
        env.update(self.parameters)
        env[cut] = residual
        logits, = torch.fx.Interpreter(self.module).run(initial_env=env, enable_io_processing=False)
        last = logits[-1].float()
        require(bool(torch.isfinite(last).all()), "nonfinite suffix logits")
        best = int(last.argmax())
        return dict(token=best, logprob=float(last.log_softmax(0)[best]))
