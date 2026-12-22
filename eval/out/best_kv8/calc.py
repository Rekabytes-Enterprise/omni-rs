def evaluate(expr):
    """Evaluate an arithmetic expression string and return a float."""
    tokens = tokenize(expr)
    parser = Parser(tokens)
    result = parser.parse_expression()
    if parser.pos != len(parser.tokens):
        raise ValueError("Unexpected trailing tokens")
    return float(result)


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
            continue
        if c.isdigit() or c == ".":
            j = i
            dot_count = 0
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                if expr[j] == ".":
                    dot_count += 1
                j += 1
            if dot_count > 1:
                raise ValueError("Invalid number literal")
            tokens.append(expr[i:j])
            i = j
            continue
        raise ValueError(f"Invalid character: {c!r}")
    return tokens


class Parser:
    """Recursive descent parser implementing precedence climbing."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def advance(self):
        token = self.peek()
        self.pos += 1
        return token

    def parse_expression(self):
        """Parse a full addition/subtraction expression."""
        value = self.parse_term()
        while self.peek() in ("+", "-"):
            op = self.advance()
            right = self.parse_term()
            if op == "+":
                value = value + right
            else:
                value = value - right
        return value

    def parse_term(self):
        """Parse a multiplication/division term."""
        value = self.parse_unary()
        while self.peek() in ("*", "/"):
            op = self.advance()
            right = self.parse_unary()
            if op == "*":
                value = value * right
            else:
                if right == 0:
                    raise ZeroDivisionError("Division by zero")
                value = value / right
        return value

    def parse_unary(self):
        """Parse a unary minus expression."""
        if self.peek() == "-":
            self.advance()
            return -self.parse_unary()
        return self.parse_primary()

    def parse_primary(self):
        """Parse a number or parenthesized expression."""
        token = self.peek()
        if token is None:
            raise ValueError("Unexpected end of expression")
        if token == "(":
            self.advance()
            value = self.parse_expression()
            if self.peek() != ")":
                raise ValueError("Missing closing parenthesis")
            self.advance()
            return value
        if token in ("+", "-", "*", "/", ")"):
            raise ValueError("Unexpected token")
        self.advance()
        try:
            return float(token)
        except ValueError:
            raise ValueError(f"Invalid number literal: {token!r}")
