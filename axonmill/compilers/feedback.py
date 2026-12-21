"""Small reference searches for the installed two-frontend integration replay."""


def decoder(request, rows):
    """Probe a smaller prompt block when the importer reports a workspace."""
    if len(rows) == 1 and rows[0].workspace_bytes:
        from .prefix import compile_plan
        width = request.plan.get("prefill_rows", 1)
        if width > 1:
            return "smaller", compile_plan(request.base, greedy=True, prefill_rows=width // 2)
