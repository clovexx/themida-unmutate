"""CFG reconstruction with symbolic branch pruning and state propagation.

The stock ``disasmEngine.dis_multiblock`` follows both edges of every
conditional branch.  Themida's mutation layer inserts control-flow noise
(junk/opaque conditional branches), so the stock CFG can grow without bound
even for a single mutated function.

This builder disassembles blocks lazily, propagates the symbolic state between
blocks, and prunes branches whose condition is provably constant (using the
exact solver in ``SymbolicExecutionEngine`` plus a bit-level known-bits
evaluator for conditions that miasm's simplifier leaves symbolic, e.g.
``(unknown | 0xA78B)[15:16]``).
"""

from __future__ import annotations

import json
import os
import time
from collections import deque

import miasm.expression.expression as m2_expr
from miasm.core.asmblock import AsmCFG, AsmBlockBad, AsmConstraint
from miasm.ir.symbexec import SymbolicExecutionEngine

from themida_unmutate.logging import logger


def _mask(size: int) -> int:
    return (1 << size) - 1


def _known_bits_add(a, b, size: int):
    av, ak = a
    bv, bk = b
    out_v = out_k = 0
    carry = 0
    carry_known = True
    for bit in range(size):
        a_bit = (av >> bit) & 1
        a_known = (ak >> bit) & 1
        b_bit = (bv >> bit) & 1
        b_known = (bk >> bit) & 1
        if a_known and b_known and carry_known:
            total = a_bit + b_bit + carry
            out_v |= (total & 1) << bit
            out_k |= 1 << bit
            carry = total >> 1
        else:
            # Once the carry is unknown, the remaining output bits are
            # generally unknown too.  Do not attempt to fake known bits.
            carry_known = False
    return out_v, out_k


def _known_bits_neg(a, size: int):
    value, known = a
    return _known_bits_add(((~value) & _mask(size), known), (1, 1), size)


def _known_bits_mul_const(a, constant: int, size: int):
    full = _mask(size)
    result = (0, full)  # zero is fully known
    shift = 0
    c = constant & full
    if c == 0:
        return result
    while c:
        if c & 1:
            av, ak = a
            result = _known_bits_add(
                result, ((av << shift) & full, (ak << shift) & full), size
            )
        c >>= 1
        shift += 1
    return result


def _known_bits(expr) -> tuple[int, int]:
    """Return ``(known_value_bits, known_mask)`` for an expression.

    Bit i of the mask is set iff bit i of the expression is known to be bit i
    of the value.  The analysis is conservative: unknown bits are simply not
    set in the mask.
    """
    size = expr.size
    full = _mask(size)

    if isinstance(expr, m2_expr.ExprInt):
        return int(expr) & full, full
    if isinstance(expr, (m2_expr.ExprId, m2_expr.ExprLoc, m2_expr.ExprMem)):
        return 0, 0
    if isinstance(expr, m2_expr.ExprSlice):
        value, known = _known_bits(expr.arg)
        return (value >> expr.start) & _mask(size), (known >> expr.start) & _mask(size)
    if isinstance(expr, m2_expr.ExprCompose):
        value = known = 0
        pos = 0
        for arg in expr.args:
            av, ak = _known_bits(arg)
            # Only known bits are written; unknown bits stay zero in value and
            # clear in the mask.
            value |= (av & ak) << pos
            known |= ak << pos
            pos += arg.size
        return value & full, known & full
    if isinstance(expr, m2_expr.ExprCond):
        cv, ck = _known_bits(expr.cond)
        cond_full = _mask(expr.cond.size)
        if ck == cond_full:
            return _known_bits(expr.src1) if cv != 0 else _known_bits(expr.src2)
        # Any known one bit makes the unsigned condition definitely true.
        if cv & ck:
            return _known_bits(expr.src1)
        v1, k1 = _known_bits(expr.src1)
        v2, k2 = _known_bits(expr.src2)
        same = ~(v1 ^ v2) & k1 & k2 & full
        return v1 & same, same
    if isinstance(expr, m2_expr.ExprOp):
        op = expr.op
        args = expr.args

        if op == "==":
            a, b = args
            av, ak = _known_bits(a)
            bv, bk = _known_bits(b)
            arg_full = _mask(a.size)
            if a == b:
                return 1, 1
            if (av ^ bv) & ak & bk:
                return 0, 1
            if ak == arg_full and bk == arg_full:
                return (1 if av == bv else 0), 1
            return 0, 0

        if op == "!=":
            value, known = _known_bits(m2_expr.ExprOp("==", *args))
            return (~value) & 1, known

        if op in ("&", "|", "^"):
            av, ak = _known_bits(args[0])
            for arg in args[1:]:
                bv, bk = _known_bits(arg)
                res_v = res_k = 0
                for bit in range(size):
                    k1 = (ak >> bit) & 1
                    v1 = (av >> bit) & 1
                    k2 = (bk >> bit) & 1
                    v2 = (bv >> bit) & 1
                    if k1 and k2:
                        res_k |= 1 << bit
                        if op == "&":
                            res_v |= (v1 & v2) << bit
                        elif op == "|":
                            res_v |= (v1 | v2) << bit
                        else:
                            res_v |= (v1 ^ v2) << bit
                    elif op == "&":
                        if (k1 and v1 == 0) or (k2 and v2 == 0):
                            res_k |= 1 << bit
                    elif op == "|":
                        if k1 and v1 == 1:
                            res_k |= 1 << bit
                            res_v |= 1 << bit
                        elif k2 and v2 == 1:
                            res_k |= 1 << bit
                            res_v |= 1 << bit
                    # xor: x ^ 0 == x, but the bit is only known if the
                    # other operand's bit is also known (already handled by
                    # the `k1 and k2` case above).  Treating bits xored with
                    # a known zero as known (with value from the *known*
                    # value bits of x) is unsound: x may have unknown bits.
                av, ak = res_v, res_k
            return av, ak

        if op == "+":
            result = _known_bits(args[0])
            for arg in args[1:]:
                result = _known_bits_add(result, _known_bits(arg), size)
            return result

        if op == "-":
            if len(args) == 1:
                return _known_bits_neg(_known_bits(args[0]), size)
            result = _known_bits(args[0])
            for arg in args[1:]:
                result = _known_bits_add(result, _known_bits_neg(_known_bits(arg), size), size)
            return result

        if op == "*":
            values = [_known_bits(arg) for arg in args]
            if all(k == full for _v, k in values):
                result = 1
                for value, _k in values:
                    result = (result * value) & full
                return result, full
            constant = 1
            unknowns = []
            for arg in args:
                if isinstance(arg, m2_expr.ExprInt):
                    constant *= int(arg)
                else:
                    unknowns.append(arg)
            if len(unknowns) == 1:
                return _known_bits_mul_const(_known_bits(unknowns[0]), constant, size)
            return 0, 0

        if op in ("<<", ">>", "a>>", ">>>", "<<<") and len(args) == 2:
            arg, shift_expr = args
            if not isinstance(shift_expr, m2_expr.ExprInt):
                return 0, 0
            shift = int(shift_expr)
            if op in (">>>", "<<<"):
                shift %= size
                value, known = _known_bits(arg)
                if shift == 0:
                    return value, known
                if op == ">>>":
                    return (
                        ((value >> shift) | (value << (size - shift))) & full,
                        ((known >> shift) | (known << (size - shift))) & full,
                    )
                return (
                    ((value << shift) | (value >> (size - shift))) & full,
                    ((known << shift) | (known >> (size - shift))) & full,
                )
            value, known = _known_bits(arg)
            if shift >= size:
                if op == "a>>":
                    # Arithmetic shift right by >= width fills the result
                    # with the sign bit (0 or all ones), not necessarily 0.
                    sign = (value >> (size - 1)) & 1
                    sign_known = (known >> (size - 1)) & 1
                    if sign_known:
                        return ((full if sign else 0), full)
                    return 0, 0
                return (0, full) if op in (">>", "<<") else (0, 0)
            if op == "<<":
                return (value << shift) & full, (known << shift) & full
            if op == ">>":
                return value >> shift, known >> shift
            if op == "a>>":
                sign_known = (known >> (size - 1)) & 1
                sign = (value >> (size - 1)) & 1
                res_v = value >> shift
                res_k = known >> shift
                if sign_known:
                    fill = ((1 << shift) - 1) << (size - shift)
                    res_k |= fill
                    if sign:
                        res_v |= fill
                return res_v & full, res_k & full

        if op == "parity":
            value, known = _known_bits(args[0])
            if known == full:
                return bin(value).count("1") & 1, 1
            return 0, 0

    return 0, 0


def _condition_value(expr) -> int | None:
    """Return 1/0 if the unsigned condition is provably true/false, else None."""
    value, known = _known_bits(expr)
    full = _mask(expr.size)
    if value & known:
        return 1
    if known == full:
        return 0
    return None


# Instructions that are invalid in 64-bit mode (or otherwise characteristic of
# misaligned/decoy data decoded as code).  A real x86-64 mutated block cannot
# legitimately contain them.
_INVALID_X64_MNEMONICS = {
    # Invalid or illegal in 64-bit mode.
    "AAA", "AAS", "AAD", "AAM", "DAA", "DAS", "INTO", "SALC",
    "BOUND", "ARPL", "LES", "LDS", "LSS", "LFS", "LGS",
    "IRET", "IRETD", "IRETQ", "RETF", "RETFQ", "RETFD",
    # Privileged/invalid in normal user-mode code; appear in decoy garbage.
    "INT", "IN", "OUT", "INS", "OUTS", "INSB", "INSW", "INSD",
    "OUTSB", "OUTSW", "OUTSD", "HLT", "CLI", "STI",
    # Short-only control transfers are characteristic of garbage/decoy code in
    # this mutation layer; they also cannot be relocated by miasm's rebuilder.
    "LOOP", "LOOPE", "LOOPNE", "LOOPEW", "LOOPED", "LOOPNE", "JCXZ", "JECXZ", "JRCXZ",
}


_INSTRUCTION_PREFIXES = {
    "REP", "REPE", "REPZ", "REPNE", "REPNZ", "LOCK",
    "XACQUIRE", "XRELEASE",
}


def _instruction_mnemonic(line) -> str:
    tokens = str(line).split() if str(line).strip() else []
    for token in tokens:
        mnemonic = token.upper()
        if "." in mnemonic:
            mnemonic = mnemonic.split(".")[0]
        if mnemonic in _INSTRUCTION_PREFIXES:
            continue
        return mnemonic
    return ""


def _block_is_decoy(block) -> bool:
    for line in block.lines:
        mnemonic = _instruction_mnemonic(line)
        if mnemonic in _INVALID_X64_MNEMONICS:
            return True
        # PUSH/POP of DS/ES/SS are invalid in 64-bit mode.
        if mnemonic in ("PUSH", "POP") and line.args:
            arg = line.args[0]
            if arg.is_id() and arg.name in ("DS", "ES", "SS"):
                return True
    return False

def _get_offset(loc_db, expr) -> int | None:
    if isinstance(expr, m2_expr.ExprInt):
        return int(expr)
    if isinstance(expr, m2_expr.ExprLoc):
        return loc_db.get_location_offset(expr.loc_key)
    return None


def _eval_ir_mini_cfg(engine_cls, lifter, loc_db, block, state,
                      image_getbytes, image_range, stop_before_call=False):
    """Symbolically execute the whole IR of a single asm block.

    Miasm's lifter may split one asm block into several IR blocks when it
    encounters instructions such as ``CMOVcc`` (the condition is lowered as an
    internal branch).  ``eval_updt_irblock()`` on the entry IR block alone
    would then stop at the CMOV and lose all following instructions of the
    asm block.  Walk the internal IR CFG instead, merging states at internal
    joins, and return ``(dst, final_state)`` at the real asm block exit(s).

    When ``stop_before_call`` is set, the final IR block ending with a CALL
    is executed without the call's own IR assignments (pre-call state used by
    the ``return``/``stop`` call modes).
    """
    asmcfg_single = AsmCFG(loc_db)
    asmcfg_single.add_block(block)
    ircfg = lifter.new_ircfg_from_asmcfg(asmcfg_single)
    entry = block.loc_key
    if entry not in ircfg.blocks:
        return None, state

    offset_to_ir = {}
    for lk in ircfg.blocks:
        off = loc_db.get_location_offset(lk)
        if off is not None:
            offset_to_ir.setdefault(off, lk)

    def _internal_loc(expr):
        if isinstance(expr, m2_expr.ExprLoc):
            return expr.loc_key if expr.loc_key in ircfg.blocks else None
        off = _get_offset(loc_db, expr)
        if off is not None:
            return offset_to_ir.get(off)
        return None

    def _normalize_dst(value):
        if isinstance(value, m2_expr.ExprCond):
            return value
        off = _get_offset(loc_db, value)
        if off is not None:
            return m2_expr.ExprInt(off, 64)
        return value

    pending = {entry: state}
    todo = deque([entry])
    exits = []
    steps = 0
    while todo and steps < 256:
        steps += 1
        lk = todo.popleft()
        cur_state = pending.get(lk)
        if cur_state is None:
            continue
        irb = ircfg.blocks[lk]
        sb = engine_cls(lifter, image_getbytes=image_getbytes, image_range=image_range)
        sb.set_state(cur_state)
        try:
            assignblks = irb.assignblks
            if stop_before_call and assignblks:
                last_instr = getattr(assignblks[-1], "instr", None)
                if (last_instr is not None and
                        _instruction_mnemonic(last_instr) == "CALL"):
                    for ab in assignblks[:-1]:
                        sb.eval_updt_assignblk(ab)
                    exits.append((None, sb.get_state()))
                    continue
            dst = sb.eval_updt_irblock(irb)
            nst = sb.get_state()
        except Exception:
            return None, state

        if isinstance(dst, m2_expr.ExprCond):
            cond = dst.cond
            if cond.is_int():
                cond_val = int(cond) != 0
            else:
                cond_val = _condition_value(cond)
            has_internal = (_internal_loc(dst.src1) is not None or
                            _internal_loc(dst.src2) is not None)
            if has_internal:
                branches = ([dst.src1, dst.src2] if cond_val is None
                            else [dst.src1 if cond_val else dst.src2])
                for branch in branches:
                    internal = _internal_loc(branch)
                    if internal is not None:
                        if internal in pending:
                            merged = pending[internal].merge(nst)
                            if merged != pending[internal]:
                                pending[internal] = merged
                                todo.append(internal)
                        else:
                            pending[internal] = nst
                            todo.append(internal)
                    else:
                        exits.append((_normalize_dst(branch), nst))
            else:
                if cond_val is not None:
                    chosen = dst.src1 if cond_val else dst.src2
                    exits.append((_normalize_dst(chosen), nst))
                else:
                    exits.append((dst, nst))
        else:
            internal = _internal_loc(dst)
            if internal is not None:
                if internal in pending:
                    merged = pending[internal].merge(nst)
                    if merged != pending[internal]:
                        pending[internal] = merged
                        todo.append(internal)
                else:
                    pending[internal] = nst
                    todo.append(internal)
            else:
                exits.append((_normalize_dst(dst), nst))

    if len(exits) != 1:
        return None, state
    return exits[0]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw, 0)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, raw)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r", name, raw)
        return default


class _ImageSymbolicEngine(SymbolicExecutionEngine):
    """Symbolic engine that falls back to constant image memory on reads.

    The binary's initialized image contents are known constants; miasm's
    default symbolic engine treats them as unknown unless explicitly seeded.
    Reading constant image data (tables, embedded pointers, mutation keys in
    ``.HB8``/``.rdata``) resolves many opaque predicates.
    """

    def __init__(self, lifter, image_getbytes=None, image_range=None):
        super().__init__(lifter)
        self._image_getbytes = image_getbytes
        self._image_range = image_range
        self._image_cache = {}

    def _image_chunk(self, addr: int, size: int):
        fn = self._image_getbytes
        if fn is None:
            return None
        if self._image_range is not None:
            lo, hi = self._image_range
            if addr < lo or addr + size > hi:
                return None
        key = (addr, size)
        if key in self._image_cache:
            return self._image_cache[key]
        try:
            data = fn(addr, size)
        except Exception:
            data = None
        if data is not None and len(data) == size:
            self._image_cache[key] = data
        else:
            data = None
        return data

    def mem_read(self, expr):
        val = super().mem_read(expr)
        if isinstance(val, m2_expr.ExprInt) or not expr.ptr.is_int():
            return val
        nbytes = expr.size // 8
        addr = int(expr.ptr)
        if nbytes <= 0:
            return val
        if isinstance(val, m2_expr.ExprMem):
            data = self._image_chunk(addr, nbytes)
            if data is not None:
                return m2_expr.ExprInt(int.from_bytes(data, "little"), expr.size)
            return val
        # Partially known read (ExprCompose with unknown bytes): fill unknown
        # bytes from the image when all state bytes are concrete and the rest
        # can be supplied by the image.
        if isinstance(val, m2_expr.ExprCompose):
            out = 0
            for i in range(nbytes):
                byte_mem = m2_expr.ExprMem(m2_expr.ExprInt(addr + i, 64), 8)
                bval = super().mem_read(byte_mem)
                if bval.is_int():
                    byte = int(bval) & 0xFF
                else:
                    data = self._image_chunk(addr + i, 1)
                    if data is None:
                        return val
                    byte = data[0]
                out |= byte << (8 * i)
            return m2_expr.ExprInt(out, expr.size)
        return val


def _parse_int(value) -> int:
    if isinstance(value, int):
        return value
    text = str(value).strip()
    try:
        return int(text, 0)
    except ValueError:
        # Allow bare hexadecimal values (e.g. register dumps without "0x").
        return int(text, 16)


def _parse_init_regs(value) -> dict[str, int]:
    """Parse initial register seeds.

    Accepts a dict, a JSON object/string (``{"RAX": "0x..."}``), a path to a
    JSON file prefixed with ``@``, or ``"RAX=0x...,RSP=..."``.
    """
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(k).upper(): _parse_int(v) for k, v in value.items()}
    text = str(value).strip()
    if text.startswith("@"):
        with open(text[1:], "r", encoding="utf-8") as fh:
            text = fh.read().strip()
    if text.startswith("{"):
        data = json.loads(text)
        return {str(k).upper(): _parse_int(v) for k, v in data.items()}
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, raw = part.partition("=")
        if not sep:
            raise ValueError("invalid init_regs item %r" % part)
        out[name.strip().upper()] = _parse_int(raw)
    return out


def _parse_init_mem(value) -> list[tuple[int, bytes]]:
    """Parse initial memory seeds.

    Accepts a list of ``(addr, bytes|hexstr)`` pairs, a JSON structure
    ``{"regions": [{"addr": ..., "hex": "..."}]}``, or a path to such a JSON
    file (plain path or prefixed with ``@``).
    """
    if not value:
        return []
    data = value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("@"):
            path = text[1:]
        elif os.path.exists(text):
            path = text
        else:
            path = None
        if path is not None:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("regions", [])
    regions = []
    for item in data:
        if isinstance(item, dict):
            addr = _parse_int(item["addr"])
            raw = item.get("hex", item.get("data"))
        else:
            addr = _parse_int(item[0])
            raw = item[1]
        if isinstance(raw, str):
            blob = bytes.fromhex(raw)
        else:
            blob = bytes(raw)
        regions.append((addr, blob))
    return regions


def build_asmcfg(miasm_ctx, start_addr: int, **overrides) -> AsmCFG:
    """Build a symbolic-pruned ``AsmCFG`` starting at ``start_addr``.

    Supported env/overrides:
      call_mode: "return" (default), "fallthrough", "stop", "inline"
      unknown_policy: "both" (default), "fallthrough", "taken"
      max_blocks (default 2000), time_limit seconds (default 30)
      init_regs: dict / JSON / "RAX=0x...,..." initial register state
      init_mem: list of (addr, bytes) or JSON file initial memory contents

    The analysis is a worklist fixed point: when a block is reached through
    several paths, its incoming symbolic states are merged (only values equal
    on all paths are kept), and the block is re-processed if the merged state
    changed.  This keeps branch pruning sound on joins instead of trusting the
    first path that happens to reach the block.
    """
    loc_db = miasm_ctx.loc_db
    mdis = miasm_ctx.mdis
    lifter = miasm_ctx.lifter

    image_getbytes = None
    image_range = None
    image_mem_opt = overrides.get("image_mem", os.environ.get("THEMIDA_CFG_IMAGE_MEM", "1"))
    if str(image_mem_opt).lower() not in ("0", "false", "no", "off"):
        container = getattr(miasm_ctx, "container", None)
        bin_stream = getattr(container, "bin_stream", None)
        getbytes = getattr(bin_stream, "getbytes", None)
        if getbytes is not None:
            def image_getbytes(addr, size, _getbytes=getbytes):
                return _getbytes(addr, size)
            executable = getattr(container, "executable", None)
            nthdr = getattr(executable, "NThdr", None)
            img_base = getattr(nthdr, "ImageBase", None)
            img_size = getattr(nthdr, "sizeofimage", None)
            if isinstance(img_base, int) and isinstance(img_size, int) and img_size > 0:
                image_range = (img_base, img_base + img_size)
    engine_cls = _ImageSymbolicEngine

    call_mode = overrides.get("call_mode", os.environ.get("THEMIDA_CFG_CALL_MODE", "return"))
    unknown_policy = overrides.get("unknown_policy", os.environ.get("THEMIDA_CFG_UNKNOWN_POLICY", "both"))
    max_blocks = overrides.get("max_blocks", _env_int("THEMIDA_CFG_MAX_BLOCKS", 2000))
    time_limit = overrides.get("time_limit", _env_float("THEMIDA_CFG_TIME_LIMIT", 30.0))
    init_regs = _parse_init_regs(overrides.get("init_regs", os.environ.get("THEMIDA_CFG_INIT_REGS")))
    init_mem = _parse_init_mem(overrides.get("init_mem", os.environ.get("THEMIDA_CFG_INIT_MEM")))
    if call_mode not in ("return", "fallthrough", "stop", "inline"):
        raise ValueError("invalid call_mode %r" % call_mode)
    if unknown_policy not in ("both", "fallthrough", "taken"):
        raise ValueError("invalid unknown_policy %r" % unknown_policy)

    init_se = engine_cls(lifter, image_getbytes=image_getbytes, image_range=image_range)
    for reg_name, value in init_regs.items():
        size = 64 if reg_name.startswith("R") else 32
        init_se.symbols[m2_expr.ExprId(reg_name, size)] = m2_expr.ExprInt(
            value & _mask(size), size
        )
    for base_addr, blob in init_mem:
        for offset, byte in enumerate(blob):
            init_se.symbols[
                m2_expr.ExprMem(m2_expr.ExprInt(base_addr + offset, 64), 8)
            ] = m2_expr.ExprInt(byte, 8)
    init_state = init_se.get_state()

    entry_states = {start_addr: init_state}
    dirty = {start_addr}
    todo = deque([start_addr])
    attempted_bad = set()
    blocks_by_addr = {}
    block_nexts = {}
    edges = {}
    parents = {}
    ordered = []
    block_status = {}
    sample_by_addr = {}
    stats = {
        "blocks": 0,
        "bad": 0,
        "resolved": 0,
        "resolved_kb": 0,
        "unresolved": 0,
        "calls": 0,
        "block_limit": False,
        "time_limit": False,
        "reprocess": 0,
        "unresolved_samples": [],
    }
    started = time.time()

    while todo:
        if len(ordered) >= max_blocks:
            stats["block_limit"] = True
            logger.warning(
                "Symbolic CFG for 0x%x hit max_blocks=%d (unresolved=%d)",
                start_addr, max_blocks, stats["unresolved"],
            )
            break
        if time.time() - started > time_limit:
            stats["time_limit"] = True
            logger.warning(
                "Symbolic CFG for 0x%x hit time_limit=%.1fs (blocks=%d unresolved=%d)",
                start_addr, time_limit, len(ordered), stats["unresolved"],
            )
            break

        addr = todo.popleft()
        if addr not in dirty:
            continue
        dirty.discard(addr)
        state = entry_states.get(addr)
        if state is None:
            continue

        if addr in blocks_by_addr:
            block = blocks_by_addr[addr]
            stats["reprocess"] += 1
        else:
            if addr in attempted_bad:
                continue
            try:
                block, nexts = mdis._dis_block(addr, set())
            except Exception:
                attempted_bad.add(addr)
                stats["bad"] += 1
                continue
            if isinstance(block, AsmBlockBad):
                attempted_bad.add(addr)
                stats["bad"] += 1
                continue

            if _block_is_decoy(block):
                attempted_bad.add(addr)
                stats["bad"] += 1
                logger.debug("Skipping decoy-looking block 0x%x", addr)
                continue

            # A conditional/unconditional branch that targets the block's own
            # first instruction is a classic infinite-loop trap/decoy.
            if block.lines:
                last_line = block.lines[-1]
                last_mnemonic = _instruction_mnemonic(last_line)
                if (last_mnemonic == "JMP" or last_mnemonic.startswith("J") or
                        last_mnemonic == "CALL"):
                    if getattr(last_line, "args", None):
                        target = _get_offset(loc_db, last_line.args[0])
                        if last_mnemonic != "CALL" and target == addr:
                            attempted_bad.add(addr)
                            stats["bad"] += 1
                            logger.debug("Skipping self-loop decoy block 0x%x", addr)
                            continue
                        # Direct rel32 targets outside the PE image are
                        # misaligned/garbage decoys (direct calls/jumps cannot
                        # leave the image into anon/unmapped memory).
                        if (target is not None and image_range is not None and
                                not (image_range[0] <= target < image_range[1])):
                            attempted_bad.add(addr)
                            stats["bad"] += 1
                            logger.debug(
                                "Skipping block 0x%x with out-of-image target 0x%x",
                                addr, target,
                            )
                            continue

            # Blocks containing instructions unsupported by the lifter are
            # unusable for unmutating; if encountered on a branch, treat them
            # as decoy.
            try:
                check_cfg = AsmCFG(loc_db)
                check_cfg.add_block(block)
                lifter.new_ircfg_from_asmcfg(check_cfg)
            except Exception:
                attempted_bad.add(addr)
                stats["bad"] += 1
                logger.debug("Skipping un-liftable block 0x%x", addr)
                continue

            blocks_by_addr[addr] = block
            block_nexts[addr] = nexts
            ordered.append(addr)
            parents[addr] = None

        last = block.lines[-1] if block.lines else None
        mnemonic = _instruction_mnemonic(last) if last is not None else ""
        is_call = mnemonic == "CALL"
        is_ret = mnemonic in ("RET", "RETN", "RETF", "RETFQ", "RETFD")
        is_jcc = (
            (mnemonic.startswith("J") and mnemonic not in ("JMP", "JMPF"))
            or mnemonic.startswith("LOOP")
            or mnemonic in ("JECXZ", "JRCXZ", "JCXZ")
        )

        dst = None
        try:
            if is_call and call_mode in ("return", "stop"):
                dst, new_state = _eval_ir_mini_cfg(
                    engine_cls, lifter, loc_db, block, state,
                    image_getbytes, image_range, stop_before_call=True)
            else:
                dst, new_state = _eval_ir_mini_cfg(
                    engine_cls, lifter, loc_db, block, state,
                    image_getbytes, image_range)
            if new_state is state:
                logger.debug("Cannot lift block 0x%x", addr)
        except Exception as exc:
            logger.debug("Cannot lift block 0x%x: %s", addr, exc)
            new_state = state

        next_addrs = [int(n) for n in block_nexts.get(addr, []) if n is not None]
        status = "other"

        if is_call:
            status = "call"
            if call_mode == "stop":
                next_addrs = []
            elif call_mode == "inline" and dst is not None:
                callee_off = _get_offset(loc_db, dst)
                if (callee_off is not None and image_range is not None and
                        image_range[0] <= callee_off < image_range[1]):
                    # Follow the callee with the post-call state (return
                    # address is on the symbolic stack).  The caller's
                    # fallthrough is reached when a RET resolves back to it.
                    next_addrs = [callee_off]
                else:
                    # Indirect/external call: assume it returns normally with
                    # the pre-call state.
                    try:
                        _, pre_state = _eval_ir_mini_cfg(
                            engine_cls, lifter, loc_db, block, state,
                            image_getbytes, image_range, stop_before_call=True)
                        if pre_state is not state:
                            new_state = pre_state
                    except Exception:
                        pass
            # else: default "return" and "fallthrough" keep the fallthrough
            # successors.
        elif is_ret and call_mode == "inline":
            ret_off = _get_offset(loc_db, dst) if dst is not None else None
            if ret_off is None and dst is not None:
                # RET destination may still be a memory expression over the
                # symbolic stack; try to evaluate it once more in new_state.
                try:
                    sb3 = engine_cls(lifter, image_getbytes=image_getbytes,
                                     image_range=image_range)
                    sb3.set_state(new_state)
                    ret_val = sb3.eval_expr(dst)
                    for _ in range(4):
                        if not isinstance(ret_val, m2_expr.ExprMem):
                            break
                        ret_val = sb3.eval_expr(ret_val)
                    ret_off = _get_offset(loc_db, ret_val)
                except Exception:
                    ret_off = None
            if (ret_off is not None and image_range is not None and
                    image_range[0] <= ret_off < image_range[1]):
                next_addrs = [ret_off]
            else:
                next_addrs = []
        elif is_jcc and isinstance(dst, m2_expr.ExprCond):
            cond_value = None
            if dst.cond.is_int():
                cond_value = int(dst.cond) != 0
                status = "resolved"
            else:
                cond_value = _condition_value(dst.cond)
                if cond_value is not None:
                    status = "resolved_kb"

            if cond_value is not None:
                chosen = _get_offset(loc_db, dst.src1 if cond_value else dst.src2)
                next_addrs = [chosen] if chosen is not None else []
            else:
                status = "unresolved"
                taken = _get_offset(loc_db, dst.src1)
                fallthrough = _get_offset(loc_db, dst.src2)
                sample_by_addr[addr] = (addr, mnemonic, str(dst.cond), taken, fallthrough)
                if unknown_policy == "fallthrough":
                    chosen = fallthrough
                    if chosen is not None:
                        next_addrs = [chosen]
                elif unknown_policy == "taken":
                    chosen = taken
                    if chosen is not None:
                        next_addrs = [chosen]
        elif is_jcc and dst is not None and dst.is_int():
            chosen = _get_offset(loc_db, dst)
            if chosen is not None:
                next_addrs = [chosen]
                status = "resolved"

        block_status[addr] = status
        old_edges = edges.get(addr, [])
        merged_edges = list(old_edges)
        for nxt in next_addrs:
            if nxt not in merged_edges:
                merged_edges.append(nxt)
        edges[addr] = merged_edges

        for nxt in next_addrs:
            if nxt in entry_states:
                merged = entry_states[nxt].merge(new_state)
                if merged != entry_states[nxt]:
                    entry_states[nxt] = merged
                    dirty.add(nxt)
                    todo.append(nxt)
            else:
                entry_states[nxt] = new_state
                dirty.add(nxt)
                todo.append(nxt)

    # Normalize overlapping basic blocks.  A block discovered earlier may
    # span instructions that are also targeted by a branch from another path
    # (common in normal compiler code with local labels inside a straight-line
    # sequence).  Such blocks overlap in memory and cannot be rewritten
    # in place; split the containing block at the inner instruction boundary
    # and let it fall through (c_next) to the existing block at that address.
    fallthrough_heads = set()
    ordered_for_split = sorted(blocks_by_addr)
    for addr in ordered_for_split:
        block = blocks_by_addr.get(addr)
        if block is None or not block.lines:
            continue
        boundaries = []
        pos = addr
        for line in block.lines:
            boundaries.append(pos)
            pos += getattr(line, "l", 0) or 0
        end = pos
        inner = [a for a in ordered_for_split if addr < a < end]
        if not inner:
            continue
        inner_addr = inner[0]
        if inner_addr not in boundaries:
            logger.warning(
                "Block 0x%x overlaps block 0x%x at a non-instruction boundary",
                addr, inner_addr,
            )
            continue
        split_index = boundaries.index(inner_addr)
        if split_index == 0:
            continue
        tail_lines = block.lines[split_index:]
        existing = blocks_by_addr.get(inner_addr)
        if existing is not None and len(existing.lines) > 0:
            if [str(line) for line in tail_lines] != [str(line) for line in existing.lines]:
                logger.debug(
                    "Split block 0x%x tail differs from existing block 0x%x",
                    addr, inner_addr,
                )
        block.lines = block.lines[:split_index]
        edges[addr] = [inner_addr]
        block_nexts[addr] = [inner_addr]
        block_status[addr] = "other"
        fallthrough_heads.add(addr)

    # Compute statistics over unique blocks from their final branch status.
    for addr in ordered:
        st = block_status.get(addr, "other")
        if st == "call":
            stats["calls"] += 1
        elif st == "resolved":
            stats["resolved"] += 1
        elif st == "resolved_kb":
            stats["resolved"] += 1
            stats["resolved_kb"] += 1
        elif st == "unresolved":
            stats["unresolved"] += 1
    stats["unresolved_samples"] = list(sample_by_addr.values())[:100]

    # Keep only edges whose target was decoded and included in the CFG.
    valid_addrs = set(blocks_by_addr)
    for addr in list(edges):
        edges[addr] = [x for x in edges[addr] if x in valid_addrs]

    asmcfg = AsmCFG(loc_db)
    for addr in ordered:
        block = blocks_by_addr[addr]
        chosen_offsets = set(edges.get(addr, []))
        last_line = block.lines[-1] if block.lines else None
        last_mnemonic = _instruction_mnemonic(last_line) if last_line is not None else ""
        is_cond_jump = last_mnemonic.startswith("J") and last_mnemonic not in ("JMP", "JMPF")
        if (is_cond_jump and len(chosen_offsets) == 1 and
                block_status.get(addr) in ("resolved", "resolved_kb")):
            # The branch condition was statically resolved.  Replace the
            # conditional jump with an unconditional JMP so that the rebuilt
            # code always follows the resolved path and does not depend on
            # flags that may no longer be computed after simplification.
            target_off = next(iter(chosen_offsets))
            target_loc = loc_db.get_or_create_offset_location(target_off)
            jmp_instr = mdis.arch.fromstring(
                f"JMP 0x{target_off:x}", loc_db, mdis.attrib
            )
            # Keep offset/length metadata consistent for `AsmBlock.get_range()`.
            jmp_instr.offset = last_line.offset
            jmp_instr.l = max(5, last_line.l or 0)
            block.lines = list(block.lines[:-1]) + [jmp_instr]
            block.bto = {AsmConstraint(target_loc, AsmConstraint.c_to)}
            asmcfg.add_block(block)
            continue
        constraint_type = (AsmConstraint.c_next
                           if addr in fallthrough_heads else AsmConstraint.c_to)
        new_constraints = []
        seen_locs = set()
        for constraint in block.bto:
            offset = loc_db.get_location_offset(constraint.loc_key)
            if offset in chosen_offsets and constraint.loc_key not in seen_locs:
                new_constraints.append(AsmConstraint(constraint.loc_key, constraint_type))
                seen_locs.add(constraint.loc_key)
        # If a successor is not represented in the original constraints
        # (unlikely), synthesize an edge for it.
        for offset in chosen_offsets:
            if offset is None:
                continue
            loc_key = loc_db.get_or_create_offset_location(offset)
            if loc_key in seen_locs:
                continue
            new_constraints.append(AsmConstraint(loc_key, constraint_type))
            seen_locs.add(loc_key)
        block.bto = set(new_constraints)
        asmcfg.add_block(block)
    asmcfg.rebuild_edges()

    stats["blocks"] = len(ordered)
    logger.debug(
        "Symbolic CFG 0x%x: blocks=%d resolved=%d (kb=%d) unresolved=%d calls=%d bad=%d reprocess=%d",
        start_addr, stats["blocks"], stats["resolved"], stats["resolved_kb"],
        stats["unresolved"], stats["calls"], stats["bad"], stats["reprocess"],
    )
    # Expose stats to callers/tests without changing AsmCFG's public API.
    asmcfg.symbolic_cfg_stats = stats
    asmcfg.symbolic_cfg_edges = edges
    asmcfg.symbolic_cfg_parents = parents
    return asmcfg
