import ast
import operator
import numpy as np


ALLOWED_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs, "sinh": np.sinh,
    "cosh": np.cosh,
}
ALLOWED_NAMES = {"x": None, "pi": np.pi, "e": np.e}
BINOPS = {
    ast.Add: np.add, ast.Sub: np.subtract,
    ast.Mult: np.multiply, ast.Div: np.divide,
    ast.Pow: np.power, ast.Mod: np.mod,
}
UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def evaluate_expression(source: str, x: np.ndarray) -> np.ndarray:
    tree = ast.parse(source, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if node.id in ("pi", "e"):
                return ALLOWED_NAMES[node.id]
            raise ValueError("Nom autorise uniquement: x, pi, e")
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            return BINOPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARYOPS:
            return UNARYOPS[type(node.op)](visit(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ALLOWED_FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            return ALLOWED_FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError("Expression interdite. Utilisez uniquement x, les constantes pi/e et les fonctions autorisees.")

    return np.asarray(visit(tree), dtype=float)
