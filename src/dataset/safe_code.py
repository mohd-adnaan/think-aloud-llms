# static check before the authors' run_code() exec()s an LLM-written GraphBuilder program
# only straight-line code made of assignments and GraphBuilder calls with literal arguments passes
# imports, loops, other functions, attribute access on anything but the graph -> refused, never run
import ast

GRAPH_METHODS = {"explore_operation", "move_to_node", "set_subgoal"}
STATE_FUNCS = {"tuple", "sorted", "list"}


def _value_ok(node, graphs):
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, str, bool, type(None)))
    if isinstance(node, ast.Name):
        return not node.id.startswith("__")
    if isinstance(node, (ast.Tuple, ast.List)):  # a state: numbers or arithmetic on numbers only
        return all(_number_ok(e) for e in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _value_ok(node.operand, graphs)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return _value_ok(node.left, graphs) and _value_ok(node.right, graphs)
    if isinstance(node, ast.JoinedStr):  # f-strings: only plain names / constants inside
        return all(isinstance(v, ast.Constant) or (isinstance(v, ast.FormattedValue) and v.format_spec is None
                   and isinstance(v.value, (ast.Name, ast.Constant)) and _value_ok(v.value, graphs))
                   for v in node.values)
    if isinstance(node, ast.Call):
        return _call_ok(node, graphs)
    return False


def _number_ok(node):
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.Name):
        return not node.id.startswith("__")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _number_ok(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        return _number_ok(node.left) and _number_ok(node.right)
    return False


def _call_ok(node, graphs):
    f = node.func
    if isinstance(f, ast.Name) and f.id in STATE_FUNCS | {"GraphBuilder"}:
        pass
    elif (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in graphs
          and f.attr in GRAPH_METHODS):
        pass
    else:
        return False
    return (all(_value_ok(a, graphs) for a in node.args)
            and all(k.arg is not None and _value_ok(k.value, graphs) for k in node.keywords))


def is_safe_program(code: str) -> bool:
    # true if the (preprocessed) program only builds a graph
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    graphs = set()
    try:
        for st in tree.body:
            if isinstance(st, ast.Assign):
                if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name) or st.targets[0].id.startswith("__"):
                    return False
                if not _value_ok(st.value, graphs):
                    return False
                v = st.value
                if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "GraphBuilder":
                    graphs.add(st.targets[0].id)
            elif isinstance(st, ast.Expr):
                if not _value_ok(st.value, graphs):
                    return False
            elif not isinstance(st, (ast.Global, ast.Pass)):
                return False
    except RecursionError:
        return False
    return True
