"""Check observed Linux affinity without consulting the optimizer's hardware."""


def check_placement(state, *, physical=False):
    if not isinstance(state, dict):
        raise ValueError("missing CPU placement")
    launcher, active = state.get("launcher"), state.get("active")
    for mask in (launcher, active):
        if (not isinstance(mask, list) or not mask or any(type(cpu) is not int or cpu < 0 for cpu in mask)
                or mask != sorted(set(mask))):
            raise ValueError("invalid CPU placement mask")
    mode = state.get("cpu_placement")
    if (mode not in ("inherit", "pair", "compact") or not set(active).issubset(launcher)
            or len(active) != {"inherit": len(launcher), "pair": 2, "compact": 1}[mode]):
        raise ValueError("inconsistent CPU placement")
    if "topology" in state or (physical and mode == "pair"):
        cores = state.get("topology")
        if (mode != "pair" or not isinstance(cores, list) or len(cores) != 2
                or any(not isinstance(row, list) or len(row) != 2
                       or any(type(n) is not int or n < 0 for n in row) for row in cores)
                or cores[0][0] != cores[1][0] or cores[0][1] == cores[1][1]):
            raise ValueError("invalid physical core placement")
    return launcher
