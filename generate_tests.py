#!/usr/bin/env python3
"""Generate Logisim-evolution test vectors for every component of the CPU.

    python3 generate_tests.py                 generate everything in tests/
    python3 generate_tests.py --run           generate, then run all tests
    python3 generate_tests.py --run ALU_32_BIT CONTROL  run only these tests

RAM_512_BY_32 and main simulate thousands of flip-flops and can run out of memory
(they did on an 8 GB laptop). --run includes them; with little memory, name only
the other tests.

Generated (the original .circ files are never modified):
    tests/circuits/*.circ         copies in which unlabelled pins get a label
                                  (a test vector can only address labelled pins)
    tests/vectors/<test>.txt      one test vector per component
    tests/TEST_DESCRIPTIONS.txt   what each test is trying to do

By hand: open the copy in tests/circuits, open the circuit under test, then
Simulate > Test Vector > Load Vector.
"""
import contextlib
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tests"
CIRCUITS = OUT / "circuits"
VECTORS = OUT / "vectors"
FLATPAK_ID = "com.github.reds.LogisimEvolution"

M32 = 0xFFFFFFFF
HEAVY = {"RAM_512_BY_32", "main"}  # need several GB of RAM to simulate
DC = "<DC>"                      # "don't care" output
rng = random.Random(20)          # fixed seed: same vectors every time

# --------------------------------------------------------------------------
# Instruction set, inferred from CONTROL, INS_TYPE and main.
# CHECK THIS AGAINST YOUR SPEC.
#   instruction = srcB/imm[31:23] srcA[22:14] dest/target[13:5] opcode[4:0]
#   main connects bit 0 of every bus to the HIGHEST numbered memory pin: bit 0 of
#   the instruction is O31/I31 and bit 0 of an address is A08.
#   opcode bit 3 = 1: second operand is M[srcB]; 0: 9-bit zero-extended immediate
#   JEZ jumps to target when M[srcA] is 0
# --------------------------------------------------------------------------
NOP, NOT, OR, AND, ADD, NEG, SUB = range(7)
REG = 0b01000
JEZ = 0b10000

ALU_FUNCTION = {
    NOT: lambda a, b: ~b & M32,
    OR: lambda a, b: a | b,
    AND: lambda a, b: a & b,
    ADD: lambda a, b: (a + b) & M32,
    NEG: lambda a, b: -b & M32,
    SUB: lambda a, b: (a - b) & M32,
}
OP_NAMES = {NOT: "NOT", OR: "OR", AND: "AND", ADD: "ADD", NEG: "NEG", SUB: "SUB"}
# CONTROL outputs: ISOLATE ISO_MODE NEG SET_A_ZERO CHOOSE.
# SET_A_ZERO is active low (0 forces A to 0). CHOOSE: 0 = sum, 1 = carries.
CONTROL_SIGNALS = {
    NOT: (1, 1, 0, 0, 0),        # sum with carries forced to 1:   0 XNOR B
    OR: (1, 1, 0, 1, 1),         # carries with carry-in forced to 1
    AND: (1, 0, 0, 1, 1),        # carries with carry-in forced to 0
    ADD: (0, DC, 0, 1, 0),
    NEG: (0, DC, 1, 0, 0),       # 0 + (-B)
    SUB: (0, DC, 1, 1, 0),       # A + (-B)
}

# --------------------------------------------------------------------------
# Labels for unlabelled pins: {(file, circuit): {(x, y): label}}
# --------------------------------------------------------------------------
def column(x, ys, fmt, high):
    """Label a vertical run of pins, topmost pin = bit `high`."""
    return {(x, y): fmt % (high - i) for i, y in enumerate(ys)}


def row(xs, y, fmt, high):
    """Label a horizontal run of pins, leftmost pin = bit `high`."""
    return {(x, y): fmt % (high - i) for i, x in enumerate(xs)}


WORD_PINS = {**row(range(200, 3611, 110), 200, "I%02d", 31),
             **row(range(240, 3651, 110), 500, "O%02d", 31)}


def decoder_pins(x, first_y, n):
    ys, y = [], first_y
    for i in range(n):
        ys.append(y)
        y += 20 if i % 2 == 0 else 60
    return {(x, y): "Y%02d" % i for i, y in enumerate(ys)}


LABELS = {
    ("ALU32", "AND_9B"): {
        **column(160, range(120, 761, 80), "A%d", 8),
        **column(160, range(840, 1001, 20), "B%d", 8),
        **column(550, range(140, 781, 80), "C%d", 8)},
    ("BIT_EXTENDER", "EXTENDER"): {(580, 220): "IN", (590, 290): "OUT"},
    ("IS_ZERO", "IS_ZERO_CIRC"): {(190, 1450): "IN"},
    ("CONTROL", "STATUS_CODES"): row(range(70, 691, 20), 110, "I%02d", 31),
    ("RAM_ROW_2", "RAM_ROW_2"): {
        (15170, 1490 + 50 * i): "O%02d" % i for i in range(32)},
    ("RAM_ROW_2", "RAM_ROW_2_WORD_2"): WORD_PINS,
    ("main", "WORD"): WORD_PINS,
    ("main", "DEC_4_TO_16"): decoder_pins(480, 20, 16),
    ("main", "DEC_5_TO_32"): decoder_pins(620, 180, 32),
}

# --------------------------------------------------------------------------
# Test bookkeeping
# --------------------------------------------------------------------------
TESTS = []


class Test:
    """One vector file. Columns are 'NAME' or 'NAME[width]'."""

    def __init__(self, circuit, file, columns, purpose, name=None, circ=None):
        self.circuit, self.file, self.purpose = circuit, file, purpose
        self.name = name or circuit
        self.circ = circ or f"{file}_TEST.circ"
        self.columns = columns
        self.widths = [int(m[1]) if (m := re.search(r"\[(\d+)\]", c)) else 1
                       for c in columns]
        self.rows = []
        self.set = self.seq = 0
        TESTS.append(self)

    def add(self, *values, note=""):
        """Independent (combinational) row."""
        assert len(values) == len(self.columns), (self.name, values)
        self.rows.append((values, 0, 0, note))

    def begin(self):
        """Start a sequence; the circuit is reset before its first step."""
        self.set += 1
        self.seq = 0

    def step(self, *values, note=""):
        """Next step of the current sequence (state is kept)."""
        self.add(*values, note=note)
        self.seq += 1
        self.rows[-1] = (values, self.set, self.seq, note)

    def write(self):
        sequential = self.set > 0
        lines = [f"# {self.name}: " + " ".join(self.purpose.split())]
        lines.append(" ".join(self.columns) + (" <set> <seq>" if sequential else ""))
        for values, s, q, note in self.rows:
            cells = [v if isinstance(v, str) else format(v, f"0{w}b")
                     for v, w in zip(values, self.widths)]
            if sequential:
                cells += [str(s), str(q)]
            lines.append(" ".join(cells) + (f"  # {note}" if note else ""))
        (VECTORS / f"{self.name}.txt").write_text("\n".join(lines) + "\n")


def names(fmt, n):
    return [fmt % i for i in reversed(range(n))]


def bits(value, n):
    return [value >> i & 1 for i in reversed(range(n))]


EDGE = [0, 1, 5, 0x7FFFFFFF, 0x80000000, M32, 0xAAAAAAAA, 0x12345678]


def words(n):
    return EDGE + [rng.getrandbits(32) for _ in range(n)]


def pairs(n):
    return ([(0, 0), (5, 3), (3, 5), (M32, 1), (M32, M32), (0x7FFFFFFF, 1),
             (0x80000000, 0x80000000), (0x0F0F0F0F, 0x01010101),
             (0xAAAAAAAA, 0x55555555)]
            + [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(n)])


def adder(a, b, iso_mode, isolate, cin, width):
    """Correct sum and per-bit carry-out of the isolating ripple adder."""
    s = c = 0
    carry = cin
    for i in range(width):
        x, y = a >> i & 1, b >> i & 1
        into = iso_mode if isolate else carry
        total = x + y + into
        s |= (total & 1) << i
        carry = total >> 1
        c |= carry << i
    return s, c


# --------------------------------------------------------------------------
# PC.circ
# --------------------------------------------------------------------------
def pc_tests():
    t = Test("INCREMENT", "PC", ["CUR[9]", "INC[9]"], """
        Adds 1 to the 9-bit PC. All 512 inputs are checked, so every carry
        chain and the wrap-around 511 -> 0 are covered.""")
    for v in range(512):
        t.add(v, (v + 1) % 512)

    t = Test("PROGRAM_COUNTER", "PC",
             ["NEW_CNT[9]", "SET_EN", "CLK", "CUR_CNT[9]"], """
        9-bit PC register. Starts at 0, loads NEW_CNT on a rising clock edge
        when SET_EN=1, holds when SET_EN=0, and ignores NEW_CNT while the clock is
        steady. One walking 1 per bit detects swapped or shorted bits.""")
    t.begin()
    q = 0
    t.step(0, 0, 0, 0, note="reset")
    for j, load in [(511, 0)] + [(1 << i, 1) for i in range(9)] + [
            (511, 1), (0, 0), (0b101010101, 1), (0, 1)]:
        t.step(j, load, 0, q, note="set up, no edge yet")
        q = j if load else q
        t.step(j, load, 1, q, note="load" if load else "hold")
        t.step(j ^ 511, load, 1, q, note="input changes, clock high")


# --------------------------------------------------------------------------
# ALU32.circ
# --------------------------------------------------------------------------
def alu_tests():
    t = Test("MUX_2_TO_1_1BIT", "ALU32", ["A0", "B0", "S", "C0"], """
        Full truth table of the 1-bit 2:1 mux: S=0 gives A0, S=1 gives B0.""")
    for v in range(8):
        a, b, s = bits(v, 3)
        t.add(a, b, s, b if s else a)

    t = Test("MUX_2_TO_1_32BIT", "ALU32", ["A[32]", "B[32]", "S", "C[32]"], """
        32-bit 2:1 mux: S=0 gives A, S=1 gives B, with no bits swapped.""")
    for a, b in pairs(12):
        t.add(a, b, 0, a)
        t.add(a, b, 1, b)

    t = Test("MUX_4_TO_1_1BIT", "ALU32", ["A[4]", "S[2]", "B"], """
        Full truth table of the 1-bit 4:1 mux: B = A[S].""")
    for a in range(16):
        for s in range(4):
            t.add(a, s, a >> s & 1)

    t = Test("MUX_4_TO_1_32BIT", "ALU32",
             ["A0[32]", "A1[32]", "A2[32]", "A3[32]", "S[2]", "B[32]"], """
        32-bit 4:1 mux: S=n routes input An. (Not used by the CPU.)""")
    for _ in range(8):
        a = [rng.getrandbits(32) for _ in range(4)]
        for s in range(4):
            t.add(*a, s, a[s])

    t = Test("AND_32BIT", "ALU32", ["A[32]", "B[32]", "C[32]"], """
        Bitwise AND of two words. The ALU uses it to force A to zero.""")
    for a, b in pairs(16):
        t.add(a, b, a & b)
    for i in range(32):
        t.add(1 << i, M32, 1 << i)

    t = Test("TWO_COMP_32BIT", "ALU32", ["A[32]", "B[32]"], """
        Two's complement: B = -A. Includes 0, the most negative number and a
        walking 1, which exercises the 'invert above the lowest 1' chain.""")
    for a in words(16) + [1 << i for i in range(32)]:
        t.add(a, -a & M32)

    t = Test("ADDER_ISO_4BIT", "ALU32",
             ["A[4]", "B[4]", "ISO_M", "ISO", "CIN", "S[4]", "C[4]"], """
        Exhaustive test (2048 rows) of the 4-bit adder slice. ISO=0: normal
        addition with CIN. ISO=1: carries are cut and replaced by ISO_M, so S is
        XOR/XNOR and C is AND/OR. C[n] must be the carry out of bit n; in
        particular C[3] must be the carry into the next slice.""")
    for v in range(2048):
        a, b, m, iso, cin = v >> 7, v >> 3 & 15, v >> 2 & 1, v >> 1 & 1, v & 1
        t.add(a, b, m, iso, cin, *adder(a, b, m, iso, cin, 4))

    t = Test("ADDER_ISO_32BIT", "ALU32",
             ["A[32]", "B[32]", "ISO_MODE", "ISOLATE", "CIN", "S[32]", "C[32]"], """
        Eight 4-bit slices chained together. Checks sums whose carries cross the
        slice boundaries, CIN, and the isolated (bitwise) modes.""")
    for a, b in pairs(12):
        for m, iso, cin in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 1, 0)):
            t.add(a, b, m, iso, cin, *adder(a, b, m, iso, cin, 32))

    t = Test("ALU_32_BIT", "ALU32", ["A[32]", "B[32]", "CONTROL[5]", "ALU[32]"], """
        Drives the raw control bits and checks NOT, OR, AND, ADD, NEG, SUB, XOR
        and pass-B. CONTROL bits: 0=ISOLATE, 1=ISO_MODE, 2=NEG, 3=SET_A_ZERO (0
        forces A to 0), 4=CHOOSE (0=sum, 1=carries). Independent of the CONTROL
        circuit, so a failure here is in the ALU.""")
    functions = {
        "NOT": (0b00011, ALU_FUNCTION[NOT]), "OR": (0b11011, ALU_FUNCTION[OR]),
        "AND": (0b11001, ALU_FUNCTION[AND]), "ADD": (0b01000, ALU_FUNCTION[ADD]),
        "NEG": (0b00100, ALU_FUNCTION[NEG]), "SUB": (0b01100, ALU_FUNCTION[SUB]),
        "XOR": (0b01001, lambda a, b: a ^ b), "pass B": (0b10011, lambda a, b: b)}
    for op, (control, function) in functions.items():
        for a, b in pairs(8):
            t.add(a, b, control, function(a, b), note=op)

    nine = [0, 1, 2, 0x100, 0x1FF, 0x0AA, 0x155] + [1 << i for i in range(9)]
    t = Test("TWO_COMP_9B", "ALU32", names("A%d", 9) + names("B%d", 9), """
        9-bit two's complement, all 512 inputs. (Not used by the CPU.)""")
    for a in range(512):
        t.add(*bits(a, 9), *bits(-a & 511, 9))
    t = Test("MUX_2_TO_1_9B", "ALU32",
             names("A%d", 9) + names("B%d", 9) + ["S"] + names("C%d", 9), """
        9-bit 2:1 mux: S=0 gives A, S=1 gives B. (Not used by the CPU.)""")
    for a in nine:
        for s in (0, 1):
            t.add(*bits(a, 9), *bits(a ^ 511, 9), s, *bits(a ^ 511 if s else a, 9))
    t = Test("AND_9B", "ALU32", names("A%d", 9) + names("B%d", 9) + names("C%d", 9),
             "9-bit bitwise AND. (Not used by the CPU.)")
    for a in nine:
        for b in nine:
            t.add(*bits(a, 9), *bits(b, 9), *bits(a & b, 9))


# --------------------------------------------------------------------------
# BIT_EXTENDER.circ, IS_ZERO.circ
# --------------------------------------------------------------------------
def small_tests():
    t = Test("EXTENDER", "BIT_EXTENDER", ["IN[9]", "OUT[32]"], """
        Zero-extends the 9-bit immediate to 32 bits; all 512 values. If your spec
        wants signed immediates this expectation must change.""")
    for v in range(512):
        t.add(v, v)

    t = Test("IS_ZERO_CIRC", "IS_ZERO", ["IN[32]", "IS_ZERO"], """
        IS_ZERO must be 1 only for 0. A walking 1 proves all 32 bits are
        connected to the OR tree.""")
    for v in words(8) + [1 << i for i in range(32)]:
        t.add(v, int(v == 0))


# --------------------------------------------------------------------------
# CONTROL.circ
# --------------------------------------------------------------------------
def control_tests():
    t = Test("CONTROL", "CONTROL", ["OP[5]", "ISOLATE", "ISO_MODE", "NEG",
                                    "SET_A_ZERO", "CHOOSE", "SET_B_OR_VAL"], """
        Opcode -> ALU control signals for each instruction, in immediate (OP3=0)
        and register (OP3=1, SET_B_OR_VAL=1) form. ISO_MODE is "don't care" when
        ISOLATE=0. JEZ is not checked: it tests register A, not the ALU.""")
    for op, signals in CONTROL_SIGNALS.items():
        t.add(op, *signals, 0, note=OP_NAMES[op] + " immediate")
        t.add(op | REG, *signals, 1, note=OP_NAMES[op] + " register")

    t = Test("INS_TYPE", "CONTROL", ["OP[5]", "ZERO", "JUMP", "STORE"], """
        Full truth table. JUMP=1 only for JEZ (10000) with ZERO=1. STORE=1 only
        for opcodes x1..x6 with OP4=0; NOP, 7 and all OP4=1 codes never write.""")
    for op in range(32):
        for zero in (0, 1):
            t.add(op, zero, int(op == JEZ and zero),
                  int(op < 16 and 1 <= op % 8 <= 6))

    t = Test("STATUS_CODES", "CONTROL", names("I%02d", 32) + ["SIGN", "ZERO"], """
        SIGN = bit 31 of the word, ZERO = 1 only when all bits are 0.
        (Not used by the CPU.)""")
    for v in words(8) + [1 << i for i in range(32)]:
        t.add(*bits(v, 32), v >> 31, int(v == 0))

    t = Test("SEQUENCER", "CONTROL", ["CNT[2]", "STORE", "FETCH_B", "FETCH_A",
                                      "FETCH_INS"], """
        2-to-4 decoder: count 0/1/2/3 activates exactly one of FETCH_INS,
        FETCH_A, FETCH_B, STORE.""")
    for n in range(4):
        t.add(n, *bits(1 << n, 4))

    t = Test("STEP_COUNTER", "CONTROL", ["CLK", "CNT[2]"], """
        2-bit counter. Starts at 0, advances only on rising edges and wraps
        3 -> 0; three full instruction cycles are simulated.""")
    t.begin()
    for n in range(24):
        t.step(n % 2, (n + 1) // 2 % 4)


# --------------------------------------------------------------------------
# Memory: RAM_ROW_2.circ and main.circ
# --------------------------------------------------------------------------
def memory_tests():
    for circuit, file in (("BIT_CELL", "main"), ("RAM_ROW_2_BIT_CELL_2", "RAM_ROW_2")):
        t = Test(circuit, file, ["D_IN", "SEL_W", "SEL_R", "CLK", "D_OUT"], """
            One stored bit. Write 1 and 0, hold when SEL_W=0, output 0 when
            SEL_R=0, and no change without a rising clock edge.""")
        t.begin()
        for v, note in (((0, 0, 1, 0, 0), "reset value 0"),
                        ((1, 1, 1, 0, 0), "no edge yet"),
                        ((1, 1, 1, 1, 1), "write 1"), ((0, 1, 1, 1, 1), "clock high"),
                        ((0, 0, 1, 0, 1), "write disabled"), ((0, 0, 1, 1, 1), "hold"),
                        ((0, 0, 0, 1, 0), "read disabled"), ((0, 1, 1, 0, 1), "no edge yet"),
                        ((0, 1, 1, 1, 0), "write 0")):
            t.step(*v, note=note)

    for circuit, file in (("WORD", "main"), ("RAM_ROW_2_WORD_2", "RAM_ROW_2")):
        t = Test(circuit, file, names("I%02d", 32) + ["SEL_W", "SEL_R", "CLK"]
                 + names("O%02d", 32), """
            32-bit register made of bit cells: write/hold/read-disable of a whole
            word, and a walking 1 to prove that bits are not swapped.""")
        t.begin()
        stored = 0
        for v, write in [(M32, 0), (0x12345678, 1), (M32, 0)] + [
                (1 << i, 1) for i in range(32)]:
            t.step(*bits(v, 32), write, 1, 0, *bits(stored, 32))
            stored = v if write else stored
            t.step(*bits(v, 32), write, 1, 1, *bits(stored, 32))
        t.step(*bits(0, 32), 0, 0, 1, *bits(0, 32), note="SEL_R=0 reads 0")

    for circuit, n in (("DEC_4_TO_16", 4), ("DEC_5_TO_32", 5)):
        t = Test(circuit, "main", names("I%d", n) + ["Y%02d" % i for i in range(1 << n)],
                 f"{n}-to-{1 << n} address decoder: for every input exactly output "
                 "Y<input> is 1.")
        for v in range(1 << n):
            t.add(*bits(v, n), *(int(i == v) for i in range(1 << n)))

    t = Test("RAM_ROW_2", "RAM_ROW_2", names("COL_NUM%02d", 16)
             + ["ROW_NUM", "INST[32]", "SEL_W", "SEL_R", "CLK"] + names("O%02d", 32), """
        One row of 16 words. Writes a different value to every column, reads all
        back (no aliasing), then checks that nothing is written when ROW_NUM=0 or
        SEL_W=0 and that the output is 0 when the row is not selected.""")
    data = [rng.getrandbits(32) for _ in range(16)]
    t.begin()
    for c in range(16):
        for clk in (0, 1):
            t.step(*bits(1 << c, 16), 1, data[c], 1, 1, clk,
                   *bits(data[c] if clk else 0, 32), note=f"write column {c}")
    for sel_row, sel_w in ((0, 1), (1, 0)):
        for clk in (0, 1):
            t.step(*bits(1 << 5, 16), sel_row, M32, sel_w, 1, clk,
                   *bits(data[5] if sel_row else 0, 32), note="must not write")
    for c in range(16):
        t.step(*bits(1 << c, 16), 1, 0, 0, 1, 0, *bits(data[c], 32),
               note=f"read column {c}")
    t.step(*bits(1, 16), 1, 0, 0, 0, 0, *bits(0, 32), note="SEL_R=0 reads 0")

    t = Test("RAM_512_BY_32", "main", names("A%02d", 9) + names("I%02d", 32)
             + ["SEL_W", "SEL_R", "CLK"] + names("O%02d", 32), """
        Full memory. Writes unique values to addresses covering every row, every
        column and both ends, then reads them all back: a wrong or shorted
        address line shows up as an overwritten word. Also checks SEL_W=0,
        SEL_R=0 and that an unwritten address reads 0.""")
    addresses = [r << 4 | r % 16 for r in range(32)] + [1, 15, 16, 256, 496, 510]
    data = {a: rng.getrandbits(32) for a in addresses}
    t.begin()
    for a in data:
        for clk in (0, 1):
            t.step(*bits(a, 9), *bits(data[a], 32), 1, 1, clk,
                   *bits(data[a] if clk else 0, 32), note=f"write M[{a}]")
    for clk in (0, 1):
        t.step(*bits(0, 9), *bits(M32, 32), 0, 1, clk, *bits(data[0], 32),
               note="SEL_W=0 must not write")
    for a in data:
        t.step(*bits(a, 9), *bits(0, 32), 0, 1, 0, *bits(data[a], 32), note=f"read M[{a}]")
    t.step(*bits(200, 9), *bits(0, 32), 0, 1, 0, *bits(0, 32), note="never written")
    t.step(*bits(0, 9), *bits(0, 32), 0, 0, 0, *bits(0, 32), note="SEL_R=0 reads 0")


# --------------------------------------------------------------------------
# main: run a small program on the whole CPU
# --------------------------------------------------------------------------
Z = 500                              # never written, so M[Z] = 0
PROGRAM = {                          # address: (op, dest/target, srcA, srcB/imm)
    0: (OR, 1, Z, 5),                # M[1] = 5
    1: (OR, 2, Z, 3),                # M[2] = 3
    2: (ADD, 4, 1, 0x1FF),           # M[4] = 5 + 511
    3: (ADD | REG, 3, 1, 2),         # M[3] = 5 + 3
    4: (SUB | REG, 8, 1, 2),         # M[8] = 5 - 3
    5: (AND | REG, 5, 1, 2),         # M[5] = 5 & 3
    6: (OR | REG, 511, 1, 2),        # M[511] = 5 | 3
    7: (NOT | REG, 6, 0, 2),         # M[6] = ~3
    8: (NEG | REG, 9, 0, 2),         # M[9] = -3
    9: (AND, 7, 6, 0x1FF),           # M[7] = M[6] & 511
    10: (NOP, 1, 1, 2),              # must not change M[1]
    11: (OR | REG, 12, 3, 511),      # read back two stored results
    12: (JEZ, 15, 1, Z),             # M[1] = 5: not taken
    13: (JEZ, 16, Z, 1),             # M[Z] = 0: taken
    14: (OR, 13, Z, 0x0BB),          # must be skipped
    15: (OR, 13, Z, 0x0CC),          # must be skipped
    16: (OR, 14, Z, 0x1AA),          # jump target
}


def encode(instruction):
    op, dest, a, b = instruction
    return b << 23 | a << 14 | dest << 5 | op


# Output pins added to the copy of main: label -> (x, y, width)
PROBES = {"PC": (480, 250, 9), "OP": (1020, 250, 5), "F1": (1020, 530, 9),
          "F2": (1020, 710, 9), "F3": (1020, 890, 9), "REG_A": (2680, 2570, 32),
          "REG_B": (2680, 1820, 32), "ALU": (2410, 910, 32),
          "MEM_WRITE": (2250, 240, 1), "PC_JUMP": (180, 90, 1)}


def main_test():
    t = Test("main", "main", ["<clk>", "PC[9]", "OP[5]", "F1[9]", "F2[9]", "F3[9]",
                              "REG_A[32]", "REG_B[32]", "ALU[32]", "MEM_WRITE", "PC_JUMP"], """
        Whole CPU running a 17-word program: NOT, OR, AND, ADD, NEG, SUB, NOP,
        immediates, reading back stored results, JEZ not taken and JEZ taken. The
        instruction memory cannot be loaded in the original, so in the copy it is
        replaced by a ROM holding the program, and output pins are added. Each
        instruction takes 4 clock cycles; all values are checked in its STORE
        step, and MEM_WRITE must be 0 in the other steps. After the first failing
        instruction later failures may only be consequences.""", circ="main_CPU_TEST.circ")
    t.begin()
    memory, pc, clk_row = {}, 0, 0
    first = True
    while pc in PROGRAM:
        op, dest, a_address, b_address = PROGRAM[pc]
        kind, jez = op & 7, op == JEZ
        a, b = memory.get(a_address, 0), memory.get(b_address, 0)
        operand = b if op & REG else b_address
        result = ALU_FUNCTION[kind](a, operand) if kind else DC
        write = int(not jez and kind != NOP)
        jump = int(jez and a == 0)
        # One row per clock half-period; the step starts on a rising edge.
        for half in range(1 if first else 0, 8):
            clk = 0 if half % 2 else 1
            if half == 7:
                t.step(clk, pc, op, dest, a_address, b_address, a, b, result, write,
                       jump, note=f"instruction {pc}, STORE")
            else:
                settled = clk == 0
                t.step(clk, pc if settled else DC, *[DC] * 7,
                       0 if settled else DC, DC)
        first = False
        if write:
            memory[dest] = result
        pc = dest if jump else (pc + 1) % 512


# --------------------------------------------------------------------------
# Writing the circuit copies
# --------------------------------------------------------------------------
def location(component):
    return tuple(map(int, component.get("loc").strip("()").split(",")))


def component(parent, lib, x, y, name, **attributes):
    c = ET.SubElement(parent, "comp", lib=str(lib), loc=f"({x},{y})", name=name)
    for key, value in attributes.items():
        ET.SubElement(c, "a", name=key, val=str(value))
    return c


def fix_library_names(root, file):
    """Match library file names to the real files: Linux is case-sensitive."""
    actual = {p.name.lower(): p.name for p in ROOT.glob("*.circ")}
    for lib in root.findall("lib"):
        desc = lib.get("desc")
        if desc.startswith("file#"):
            wanted = desc[5:]
            if wanted.lower() not in actual:
                sys.exit(f"{file}.circ loads {wanted}, which does not exist")
            if actual[wanted.lower()] != wanted:
                print(f"WARNING: {file}.circ loads '{wanted}' but the file is called "
                      f"'{actual[wanted.lower()]}'. It will not open on Linux. "
                      "(Corrected in the test copies only.)")
                lib.set("desc", "file#" + actual[wanted.lower()])


def write_labelled_copies():
    for file in sorted({t.file for t in TESTS}):
        tree = ET.parse(ROOT / f"{file}.circ")
        fix_library_names(tree.getroot(), file)
        for circuit in tree.getroot().findall("circuit"):
            wanted = dict(LABELS.get((file, circuit.get("name")), {}))
            for c in circuit.findall("comp"):
                if c.get("name") == "Pin" and location(c) in wanted:
                    assert c.find("a[@name='label']") is None, (file, c.get("loc"))
                    ET.SubElement(c, "a", name="label", val=wanted.pop(location(c)))
            if wanted:
                sys.exit(f"{file}.circ / {circuit.get('name')}: pins have moved, "
                         f"update LABELS in {Path(__file__).name}: {wanted}")
        tree.write(CIRCUITS / f"{file}_TEST.circ", encoding="UTF-8", xml_declaration=True)


def write_cpu_copy():
    """main.circ with the instruction memory replaced by a ROM, plus probes."""
    for file in ("PC", "ALU32", "BIT_EXTENDER", "RAM_ROW_2", "IS_ZERO", "CONTROL"):
        shutil.copy(ROOT / f"{file}.circ", CIRCUITS)
    tree = ET.parse(ROOT / "main.circ")
    root = tree.getroot()
    with contextlib.redirect_stdout(None):      # already warned above
        fix_library_names(root, "main")
    circuits = {c.get("name"): c for c in root.findall("circuit")}

    # Same pins and appearance as RAM_512_BY_32, so it has the same ports.
    source = circuits["RAM_512_BY_32"]
    rom = ET.SubElement(root, "circuit", name="IMU_ROM")
    for child in source:
        if child.tag == "a":
            ET.SubElement(rom, "a", name=child.get("name"), val="IMU_ROM"
                          if child.get("name") == "circuit" else child.get("val"))
        elif child.tag == "comp" and child.get("name") == "Pin":
            rom.append(child)
            label = child.find("a[@name='label']").get("val")
            if re.fullmatch(r"[AO]\d\d", label):
                component(rom, 0, *location(child), "Tunnel", label=label)
    component(rom, 0, 200, 300, "Splitter", fanout=9, incoming=9,
              **{f"bit{i}": i for i in range(9)})
    for i in range(9):
        component(rom, 0, 220, 210 + 10 * i, "Tunnel", label=f"A{8 - i:02d}")
    memory = component(rom, 5, 200, 290, "ROM", addrWidth=9, dataWidth=32,
                       appearance="logisim_evolution")
    contents = ET.SubElement(memory, "a", name="contents")
    contents.text = "addr/data: 9 32\n" + " ".join(
        "%x" % (encode(PROGRAM[i]) if i in PROGRAM else 0)
        for i in range(max(PROGRAM) + 1)) + "\n"
    component(rom, 0, 440, 350, "Splitter", fanout=32, incoming=32,
              **{f"bit{i}": i for i in range(32)})
    for i in range(32):
        component(rom, 0, 460, 30 + 10 * i, "Tunnel", label=f"O{31 - i:02d}")

    cpu = circuits["main"]
    imu = [c for c in cpu.findall("comp") if c.get("name") == "RAM_512_BY_32"
           and location(c) == (720, 260)]
    if len(imu) != 1:
        sys.exit("main.circ: instruction memory is no longer at (720,260)")
    imu[0].set("name", "IMU_ROM")
    for label, (x, y, width) in PROBES.items():
        component(cpu, 0, x, y, "Pin", type="output", label=label, width=width)
    tree.write(CIRCUITS / "main_CPU_TEST.circ", encoding="UTF-8", xml_declaration=True)


def write_descriptions():
    lines = ["WHAT EACH TEST DOES", "===================", "",
             "Generated by generate_tests.py. Each test is tests/vectors/<name>.txt,",
             "run against the circuit named below.", ""]
    for file in dict.fromkeys(t.file for t in TESTS):
        lines += [f"{file}.circ", "-" * (len(file) + 5)]
        for t in (t for t in TESTS if t.file == file):
            lines += ["", f"{t.name}  ({len(t.rows)} rows, load in circuits/{t.circ})"]
            line = "   "
            for word in t.purpose.split():
                if len(line) + len(word) > 77:
                    lines.append(line)
                    line = "   "
                line += " " + word
            lines.append(line)
            if t.name in HEAVY:
                lines.append("    WARNING: needs a lot of memory; may crash Logisim on 8 GB of RAM.")
        lines.append("")
    lines += ["Not tested, because these circuits contain no logic:",
              "    ALU32.circ: ADDER_ISO_9B, MUX_4_TO_1_9B    main.circ: DEC_9_TO_512", ""]
    (OUT / "TEST_DESCRIPTIONS.txt").write_text("\n".join(lines))


# --------------------------------------------------------------------------
def run(selected):
    logisim = shutil.which("logisim-evolution")
    command = [logisim] if logisim else [
        "flatpak", "run", f"--filesystem={OUT}:ro", FLATPAK_ID]
    failures = 0
    for t in TESTS:
        if selected and t.name not in selected:
            continue
        result = subprocess.run(
            command + ["--test-vector", t.circuit, str(VECTORS / f"{t.name}.txt"),
                       str(CIRCUITS / t.circ)], capture_output=True, text=True)
        summary = re.search(r"Passed\D*(\d+)\D*Failed\D*(\d+)", result.stdout)
        # A run that did not execute every row is a failure, not a pass.
        ok = bool(summary) and (int(summary[1]), int(summary[2])) == (len(t.rows), 0)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.name:22}",
              f"{summary[1]} passed, {summary[2]} failed" if summary else "did not run")
        log = OUT / "logs" / f"{t.name}.log"
        if ok:
            log.unlink(missing_ok=True)         # do not keep an outdated failure
        else:
            detail = result.stdout if summary else result.stdout + result.stderr
            log.parent.mkdir(exist_ok=True)
            log.write_text(detail.replace(f"{ROOT}/", ""))
            print(f"      details: tests/logs/{t.name}.log")
    return failures


def main():
    args = sys.argv[1:]
    for directory in (CIRCUITS, VECTORS):
        directory.mkdir(parents=True, exist_ok=True)
    for build in (pc_tests, alu_tests, small_tests, control_tests, memory_tests, main_test):
        build()
    for t in TESTS:
        t.write()
    write_labelled_copies()
    write_cpu_copy()
    write_descriptions()
    print(f"Wrote {len(TESTS)} tests to {OUT}")
    if "--run" in args:
        selected = [a for a in args if a != "--run"]
        unknown = set(selected) - {t.name for t in TESTS}
        if unknown:
            sys.exit(f"Unknown tests: {', '.join(sorted(unknown))}")
        sys.exit(1 if run(selected) else 0)


if __name__ == "__main__":
    main()
