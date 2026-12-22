def evaluate(expr):
    """Evaluate an arithmetic expression string and return a float."""
    tokens = tokenize(expr)
    value, pos = parse_expression(tokens, 0)
    if pos != len(tokens):
        raise ValueError(f"Unexpected token: {tokens[pos]}")
    return value


def tokenize(expr):
    """Convert an expression string into a list of tokens."""
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
            continue
        if c in "+-*/()":
            tokens.append(c)
            i += 1
        elif c.isdigit() or c == ".":
            j = i
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            raise ValueError(f"Invalid character: {c!r}")
    return tokens


def parse_expression(tokens, pos):
    """Parse and evaluate an expression with + and - operators."""
    value, pos = parse_term(tokens, pos)
    while pos < len(tokens) and tokens[pos] in "+-":
        op = tokens[pos]
        operand, pos = parse_term(tokens, pos + 1)
        if op == "+":
            value += operand
        else:
            value -= operand
    return value, pos


def parse_term(tokens, pos):
    """Parse and evaluate a term with * and / operators."""
    value, pos = parse_factor(tokens, pos)
    while pos < len(tokens) and tokens[pos] in "*/":
        op = tokens[pos]
        operand, pos = parse_factor(tokens, pos + 1)
        if op == "*":
            value *= operand
        else:
            if operand == 0:
                raise ZeroDivisionError("division by zero")
            value /= operand
    return value, pos


def parse_factor(tokens, pos):
    """Parse a number or a parenthesized expression, handling unary minus."""
    if pos >= len(tokens):
        raise ValueError("Unexpected end of expression")
    token = tokens[pos]
    if token == "(":
        value, pos = parse_expression(tokens, pos + 1)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise ValueError("Missing closing parenthesis")
        return value, pos + 1
    if token == "-":
        value, pos = parse_factor(tokens, pos + 1)
        return -value, pos
    if token == "+":
        return parse_factor(tokens, pos + 1)
    try:
        return float(token), pos + 1
    except ValueError:
        raise ValueError(f"Invalid number: {token!r}")
