"""EIP-3855 PUSH0 simulator in pure Python.

EIP-3855 (activated in Shanghai) adds one EVM instruction:

    PUSH0  -- opcode 0x5f, gas 2, pushes the value 0 onto the stack.

Before it, pushing zero took PUSH1 0x00: two bytes of bytecode and
3 gas. PUSH0 does the same job in one byte for 2 gas, so every
replaced occurrence saves 1 byte and 1 gas -- and pushing zero is
one of the most common things compiled contracts do (zero-value
CALLs, empty returndata offsets, initialising memory, ...).

This module models:

* the gas / bytecode-size arithmetic of PUSH0 vs PUSH1 0x00,
* a bytecode optimiser that rewrites PUSH1 0x00 -> PUSH0 while
  correctly skipping over PUSH immediate data (a 0x60 0x00 pair
  inside push data is data, not code), and
* a tiny stack machine that executes PUSH0 alongside a handful of
  other opcodes, with gas accounting and stack-limit checks.

One real-world caveat the optimiser enforces: shrinking bytecode
shifts every later byte offset, which would invalidate absolute
JUMP/JUMPI destinations. Rewriting is therefore refused when the
code contains jumps, unless the caller explicitly forces it (for
example when jump destinations are recomputed afterwards).

Run the doctests with:  python3 -m doctest push0.py -v
Run the demo with:      python3 push0.py
"""

from dataclasses import dataclass

PUSH0_OPCODE = 0x5F
PUSH0_GAS = 2
PUSH1_OPCODE = 0x60
PUSH1_ZERO_GAS = 3
MAX_STACK = 1024
WORD_MODULUS = 1 << 256

# Gas costs for the small opcode subset the stack machine supports.
GAS = {
    0x00: 0,  # STOP
    0x01: 3,  # ADD
    0x02: 5,  # MUL
    0x15: 3,  # ISZERO
    0x50: 2,  # POP
    0x5F: PUSH0_GAS,  # PUSH0
    0x80: 3,  # DUP1
    0x90: 3,  # SWAP1
}
JUMP_OPCODES = {0x56, 0x57}  # JUMP, JUMPI


def _check_count(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("count must be a non-negative integer")


def push0_gas(n):
    """Gas to push zero ``n`` times with PUSH0.

    >>> push0_gas(0)
    0
    >>> push0_gas(10)
    20
    """
    _check_count(n)
    return n * PUSH0_GAS


def push1_zero_gas(n):
    """Gas to push zero ``n`` times the pre-Shanghai way, PUSH1 0x00.

    >>> push1_zero_gas(10)
    30
    """
    _check_count(n)
    return n * PUSH1_ZERO_GAS


def gas_saved(n):
    """Gas saved by using PUSH0 for ``n`` zero pushes (1 gas each).

    >>> gas_saved(10)
    10
    >>> gas_saved(0)
    0
    """
    _check_count(n)
    return push1_zero_gas(n) - push0_gas(n)


def bytecode_size_saved(n):
    """Bytecode bytes saved by ``n`` PUSH0s (1 byte each: no immediate).

    >>> bytecode_size_saved(10)
    10
    """
    _check_count(n)
    return n * (2 - 1)


def savings_report(n):
    """Full PUSH1-0x00 vs PUSH0 comparison for ``n`` zero pushes.

    >>> savings_report(4)
    {'pushes': 4, 'gas_before': 12, 'gas_after': 8, 'gas_saved': 4, 'bytes_before': 8, 'bytes_after': 4, 'bytes_saved': 4}
    """
    _check_count(n)
    return {
        "pushes": n,
        "gas_before": push1_zero_gas(n),
        "gas_after": push0_gas(n),
        "gas_saved": gas_saved(n),
        "bytes_before": 2 * n,
        "bytes_after": n,
        "bytes_saved": bytecode_size_saved(n),
    }


def encode_push0():
    """The single PUSH0 byte.

    >>> encode_push0().hex()
    '5f'
    """
    return bytes([PUSH0_OPCODE])


def encode_push1_zero():
    """The old two-byte way to push zero.

    >>> encode_push1_zero().hex()
    '6000'
    """
    return bytes([PUSH1_OPCODE, 0x00])


def _scan(bytecode):
    """Yield (offset, opcode, immediate_bytes) walking real instructions.

    PUSH1..PUSH32 immediates are consumed as data, so byte patterns
    inside them are never mistaken for opcodes. A truncated final
    PUSH yields whatever immediate bytes remain.
    """
    i = 0
    while i < len(bytecode):
        op = bytecode[i]
        if 0x60 <= op <= 0x7F:  # PUSH1..PUSH32
            width = op - 0x5F
            immediate = bytecode[i + 1 : i + 1 + width]
            yield i, op, immediate
            i += 1 + len(immediate)
        else:
            yield i, op, b""
            i += 1


def count_push1_zero(bytecode):
    """How many real PUSH1 0x00 instructions the bytecode contains.

    The 0x60 0x00 inside the PUSH2 data below is data, not code:

    >>> count_push1_zero(bytes.fromhex('6000'))       # PUSH1 0
    1
    >>> count_push1_zero(bytes.fromhex('616000'))     # PUSH2 0x6000
    0
    >>> count_push1_zero(bytes.fromhex('600060006000'))
    3
    >>> count_push1_zero(bytes.fromhex('5f5f'))       # already PUSH0
    0
    """
    return sum(
        1
        for _, op, imm in _scan(bytecode)
        if op == PUSH1_OPCODE and imm == b"\x00"
    )


def contains_jump(bytecode):
    """True if the code has a JUMP/JUMPI outside PUSH data.

    >>> contains_jump(bytes.fromhex('600056'))   # PUSH1 0, JUMP
    True
    >>> contains_jump(bytes.fromhex('615600'))   # 0x56 is PUSH2 data
    False
    """
    return any(op in JUMP_OPCODES for _, op, _ in _scan(bytecode))


@dataclass(frozen=True)
class OptimizationResult:
    bytecode: bytes
    replacements: int

    @property
    def gas_saved(self):
        """Execution gas saved each time the replaced code runs.

        >>> optimize(bytes.fromhex('60006000')).gas_saved
        2
        """
        return gas_saved(self.replacements)

    @property
    def bytes_saved(self):
        """Bytecode shrinkage, in bytes.

        >>> optimize(bytes.fromhex('60006000')).bytes_saved
        2
        """
        return bytecode_size_saved(self.replacements)


def optimize(bytecode, *, force=False):
    """Rewrite every PUSH1 0x00 to PUSH0.

    >>> optimize(bytes.fromhex('6000600101')).bytecode.hex()  # PUSH1 0, PUSH1 1, ADD
    '5f600101'
    >>> optimize(bytes.fromhex('6000600101')).replacements
    1
    >>> optimize(bytes.fromhex('6160006000')).bytecode.hex()  # PUSH2 data untouched
    '6160005f'
    >>> optimize(bytes.fromhex('5f')).replacements            # idempotent
    0

    Shrinking code shifts byte offsets, so jumps make a naive
    rewrite unsafe; it is refused unless forced:

    >>> optimize(bytes.fromhex('600056'))
    Traceback (most recent call last):
    ...
    ValueError: bytecode contains JUMP/JUMPI; rewriting would shift jump destinations (pass force=True if destinations are recomputed)
    >>> optimize(bytes.fromhex('600056'), force=True).bytecode.hex()
    '5f56'
    """
    if not force and contains_jump(bytecode):
        raise ValueError(
            "bytecode contains JUMP/JUMPI; rewriting would shift jump "
            "destinations (pass force=True if destinations are recomputed)"
        )
    out = bytearray()
    replacements = 0
    for _, op, imm in _scan(bytecode):
        if op == PUSH1_OPCODE and imm == b"\x00":
            out.append(PUSH0_OPCODE)
            replacements += 1
        else:
            out.append(op)
            out.extend(imm)
    return OptimizationResult(bytes(out), replacements)


def static_gas(bytecode):
    """Total gas of straight-line code in the supported opcode subset.

    >>> static_gas(bytes.fromhex('5f5f01'))      # PUSH0 PUSH0 ADD
    7
    >>> static_gas(bytes.fromhex('6000600001'))  # the pre-Shanghai version
    9
    >>> static_gas(bytes.fromhex('6001'))        # PUSH1 costs 3 like any PUSH
    3
    """
    total = 0
    for _, op, imm in _scan(bytecode):
        if 0x60 <= op <= 0x7F:
            if len(imm) != op - 0x5F:
                raise ValueError("truncated PUSH immediate")
            total += 3
        elif op in GAS:
            total += GAS[op]
        else:
            raise ValueError(f"unsupported opcode 0x{op:02x}")
    return total


class StackMachine:
    """Tiny EVM stack machine: PUSH0/PUSHn, ADD, MUL, ISZERO, POP,
    DUP1, SWAP1, STOP -- with gas accounting and the 1024-item
    stack limit.

    >>> vm = StackMachine()
    >>> vm.execute(bytes.fromhex('5f600101'))  # PUSH0, PUSH1 1, ADD
    [1]
    >>> vm.gas_used
    8
    >>> StackMachine().execute(bytes.fromhex('5f15'))  # PUSH0, ISZERO
    [1]
    >>> StackMachine().execute(bytes.fromhex('60025f02'))  # PUSH1 2, PUSH0, MUL
    [0]
    """

    def __init__(self):
        self.stack = []
        self.gas_used = 0

    def _push(self, value):
        if len(self.stack) >= MAX_STACK:
            raise OverflowError("stack overflow (1024 items)")
        self.stack.append(value % WORD_MODULUS)

    def _pop(self):
        if not self.stack:
            raise IndexError("stack underflow")
        return self.stack.pop()

    def execute(self, bytecode):
        """Run ``bytecode`` to completion; return the final stack.

        >>> StackMachine().execute(bytes.fromhex('01'))  # ADD on empty stack
        Traceback (most recent call last):
        ...
        IndexError: stack underflow
        >>> StackMachine().execute(bytes.fromhex('6001' * 1025))
        Traceback (most recent call last):
        ...
        OverflowError: stack overflow (1024 items)
        >>> StackMachine().execute(bytes.fromhex('5f00' '6001'))  # STOP halts
        [0]
        """
        for _, op, imm in _scan(bytecode):
            if 0x60 <= op <= 0x7F:  # PUSH1..PUSH32
                if len(imm) != op - 0x5F:
                    raise ValueError("truncated PUSH immediate")
                self.gas_used += 3
                self._push(int.from_bytes(imm, "big"))
            elif op == PUSH0_OPCODE:
                self.gas_used += PUSH0_GAS
                self._push(0)
            elif op == 0x00:  # STOP
                break
            elif op in (0x01, 0x02):  # ADD, MUL
                self.gas_used += GAS[op]
                a, b = self._pop(), self._pop()
                self._push(a + b if op == 0x01 else a * b)
            elif op == 0x15:  # ISZERO
                self.gas_used += GAS[op]
                self._push(1 if self._pop() == 0 else 0)
            elif op == 0x50:  # POP
                self.gas_used += GAS[op]
                self._pop()
            elif op == 0x80:  # DUP1
                self.gas_used += GAS[op]
                if not self.stack:
                    raise IndexError("stack underflow")
                self._push(self.stack[-1])
            elif op == 0x90:  # SWAP1
                self.gas_used += GAS[op]
                if len(self.stack) < 2:
                    raise IndexError("stack underflow")
                self.stack[-1], self.stack[-2] = self.stack[-2], self.stack[-1]
            else:
                raise ValueError(f"unsupported opcode 0x{op:02x}")
        return list(self.stack)


def demo():
    # A zero-value call setup pushes several zeros (value, offsets,
    # sizes); model a snippet with five of them.
    before = bytes.fromhex("6000" * 5 + "6001" + "01")
    result = optimize(before)
    print("before: ", before.hex(), f"({len(before)} bytes, {static_gas(before)} gas)")
    print("after:  ", result.bytecode.hex(),
          f"({len(result.bytecode)} bytes, {static_gas(result.bytecode)} gas)")
    print(f"replacements: {result.replacements}, "
          f"gas saved: {result.gas_saved}, bytes saved: {result.bytes_saved}")
    vm = StackMachine()
    print("execute after:", vm.execute(result.bytecode), f"gas used: {vm.gas_used}")
    print("100 zero pushes:", savings_report(100))


if __name__ == "__main__":
    demo()
