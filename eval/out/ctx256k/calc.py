def evaluate(expr):
    """Evaluate an arithmetic expression string and return a float.
    
    Supports +, -, *, /, parentheses, unary minus, integers, decimals,
    and arbitrary spaces. Raises ValueError for malformed input and
    ZeroDivisionError for division by zero.
    """
    tokens = tokenize(expr)
    parser = Parser(tokens)
    result = parser.parse_expression()
    if parser.pos != len(parser.tokens):
        raise ValueError("Unexpected token: %r" % parser.tokens[parser.pos])
    return float(result)


def tokenize(expr):
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
            continue
        if c in '+-*/()':
            tokens.append(c)
            i += 1
            continue
        if c.isdigit() or c == '.':
            j = i
            dot_count = 0
            while j < n and (expr[j].isdigit() or expr[j] == '.'):
                if expr[j] == '.':
                    dot_count += 1
                j += 1
            if dot_count > 1:
                raise ValueError("Invalid number: %r" % expr[i:j])
            tokens.append(expr[i:j])
            i = j
            continue
        raise ValueError("Invalid character: %r" % c)
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def parse_expression(self):
        value = self.parse_term()
        while self.pos < len(self.tokens) and self.tokens[self.pos] in '+-':
            op = self.tokens[self.pos]
            self.pos += 1
            right = self.parse_term()
            if op == '+':
                value = value + right
            else:
                value = value - right
        return value

    def parse_term(self):
        value = self.parse_unary()
        while self.pos < len(self.tokens) and self.tokens[self.pos] in '*/':
            op = self.tokens[self.pos]
            self.pos += 1
            right = self.parse_unary()
            if op == '*':
                value = value * right
            else:
                if right == 0:
                    raise ZeroDivisionError("Division by zero")
                value = value / right
        return value

    def parse_unary(self):
        if self.pos < len(self.tokens) and self.tokens[self.pos] == '-':
            self.pos += 1
            return -self.parse_unary()
        if self.pos < len(self.tokens) and self.tokens[self.pos] == '+':
            self.pos += 1
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self):
        if self.pos >= len(self.tokens):
            raise ValueError("Unexpected end of expression")
        token = self.tokens[self.pos]
        if token == '(':
            self.pos += 1
            value = self.parse_expression()
            if self.pos >= len(self.tokens) or self.tokens[self.pos] != ')':
                raise ValueError("Missing closing parenthesis")
            self.pos += 1
            return value
        if token in '+-*/()':
            raise ValueError("Unexpected token: %r" % token)
        self.pos += 1
        try:
            return float(token)
        except ValueError:
            raise ValueError("Invalid number: %r" % token)
