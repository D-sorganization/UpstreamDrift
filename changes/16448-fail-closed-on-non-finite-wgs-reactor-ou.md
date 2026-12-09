---
issue: 16448
summary: "Fail closed on non-finite WGS reactor outputs: the calc_backend router returns HTTP 422 naming the non-finite equilibrium or sizing fields instead of HTTP 200 with JSON nulls, and sizing maps ArithmeticError to 422. Pair of D-sorganization/Tools#6309."
---
