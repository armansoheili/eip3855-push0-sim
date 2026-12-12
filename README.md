# eip3855-push0-sim

A pure-Python simulator for **EIP-3855 PUSH0**, the Shanghai EVM
instruction that pushes the value `0` onto the stack.

## Background

Before Shanghai, pushing zero required `PUSH1 0x00` — two bytes of
bytecode and 3 gas. EIP-3855 adds:

| Instruction | Opcode | Gas | Bytes | Effect |
|-------------|--------|-----|-------|--------|
| `PUSH1 0x00` | `0x60 0x00` | 3 | 2 | push 0 |
| `PUSH0` | `0x5f` | 2 | 1 | push 0 |

Every replaced occurrence saves **1 gas and 1 byte**, and pushing
zero is one of the most common operations in compiled contracts
(zero-value calls, empty returndata offsets, memory initialisation).

## What's inside

`push0.py` (no dependencies) models:

- **Gas/size arithmetic** — `push0_gas`, `push1_zero_gas`,
  `gas_saved`, `bytecode_size_saved`, and a `savings_report` comparing
  the two encodings for any number of zero pushes.
- **A bytecode optimiser** — `optimize()` rewrites every real
  `PUSH1 0x00` to `PUSH0`. It scans instruction-by-instruction, so a
  `0x60 0x00` byte pair *inside* PUSH immediate data is correctly
  left alone. Because shrinking bytecode shifts byte offsets, the
  optimiser refuses code containing `JUMP`/`JUMPI` (whose absolute
  destinations would break) unless called with `force=True`.
- **A tiny stack machine** — `StackMachine` executes `PUSH0`,
  `PUSH1`–`PUSH32`, `ADD`, `MUL`, `ISZERO`, `POP`, `DUP1`, `SWAP1`,
  and `STOP`, with gas accounting, 256-bit wraparound, and the EVM's
  1024-item stack limit.

## Usage

```bash
python3 push0.py                  # demo
python3 -m doctest push0.py -v    # run the doctests
```

Example:

```python
from push0 import optimize, static_gas

before = bytes.fromhex("6000" * 5 + "6001" + "01")
result = optimize(before)
result.bytecode.hex()   # '5f5f5f5f5f600101'
result.replacements     # 5
result.gas_saved        # 5
static_gas(before)      # 21
static_gas(result.bytecode)  # 16
```

## References

- EIP-3855: PUSH0 instruction — https://eips.ethereum.org/EIPS/eip-3855
