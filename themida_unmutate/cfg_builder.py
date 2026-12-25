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

import os
import time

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
                    else:  # xor
                        if k1 and v1 == 0:
                            res_k |= 1 << bit
                            res_v |= v2 << bit
                        elif k2 and v2 == 0:
                            res_k |= 1 << bit
                            res_v |= v1 << bit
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
            if shift >= size:
                return (0, full) if op in (">>", "a>>", "<<") else (0, 0)
            value, known = _known_bits(arg)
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
    "AAA", "AAS", "AAD", "AAM", "DAA", "DAS", "INTO", "SALC",
    "BOUND", "ARPL", "LES", "LDS",
    # Short-only control transfers are characteristic of garbage/decoy code in
    # this mutation layer; they also cannot be relocated by miasm's rebuilder.
    "LOOP", "LOOPE", "LOOPNE", "LOOPEW", "LOOPED", "LOOPNE", "JCXZ", "JECXZ", "JRCXZ",
}


def _block_is_decoy(block) -> bool:
    for line in block.lines:
        mnemonic = str(line).split()[0].upper() if str(line).strip() else ""
        if "." in mnemonic:
            mnemonic = mnemonic.split(".")[0]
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


def build_asmcfg(miasm_ctx, start_addr: int, **overrides) -> AsmCFG:
    """Build a symbolic-pruned ``AsmCFG`` starting at ``start_addr``.

    Supported env/overrides:
      call_mode: "return" (default), "fallthrough", "stop"
      unknown_policy: "both" (default), "fallthrough", "taken"
      max_blocks (default 2000), time_limit seconds (default 30)
    """
    loc_db = miasm_ctx.loc_db
    mdis = miasm_ctx.mdis
    lifter = miasm_ctx.lifter

    call_mode = overrides.get("call_mode", os.environ.get("THEMIDA_CFG_CALL_MODE", "return"))
    unknown_policy = overrides.get("unknown_policy", os.environ.get("THEMIDA_CFG_UNKNOWN_POLICY", "both"))
    max_blocks = overrides.get("max_blocks", _env_int("THEMIDA_CFG_MAX_BLOCKS", 2000))
    time_limit = overrides.get("time_limit", _env_float("THEMIDA_CFG_TIME_LIMIT", 30.0))
    if call_mode not in ("return", "fallthrough", "stop"):
        raise ValueError("invalid call_mode %r" % call_mode)
    if unknown_policy not in ("both", "fallthrough", "taken"):
        raise ValueError("invalid unknown_policy %r" % unknown_policy)

    todo = [(start_addr, SymbolicExecutionEngine(lifter).get_state(), None)]
    seen = set()
    blocks_by_addr = {}
    edges = {}
    parents = {}
    ordered = []
    stats = {
        "blocks": 0,
        "bad": 0,
        "resolved": 0,
        "resolved_kb": 0,
        "unresolved": 0,
        "calls": 0,
        "block_limit": False,
        "time_limit": False,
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

        addr, state, parent = todo.pop(0)
        if addr in seen:
            continue
        seen.add(addr)

        try:
            block, nexts = mdis._dis_block(addr, set())
        except Exception:
            stats["bad"] += 1
            continue
        if isinstance(block, AsmBlockBad):
            stats["bad"] += 1
            continue

        if _block_is_decoy(block):
            stats["bad"] += 1
            logger.debug("Skipping decoy-looking block 0x%x", addr)
            continue

        # Blocks containing instructions unsupported by the lifter are unusable
        # for unmutating; if encountered on a branch, treat them as decoy.
        try:
            check_cfg = AsmCFG(loc_db)
            check_cfg.add_block(block)
            lifter.new_ircfg_from_asmcfg(check_cfg)
        except Exception:
            stats["bad"] += 1
            logger.debug("Skipping un-liftable block 0x%x", addr)
            continue

        ordered.append(addr)
        blocks_by_addr[addr] = block
        parents[addr] = parent

        last = block.lines[-1] if block.lines else None
        mnemonic = str(last).split()[0] if last else ""
        is_call = mnemonic == "CALL"
        is_jcc = (
            (mnemonic.startswith("J") and mnemonic not in ("JMP", "JMPF"))
            or mnemonic.startswith("LOOP")
            or mnemonic in ("JECXZ", "JRCXZ", "JCXZ")
        )

        dst = None
        try:
            asmcfg_single = AsmCFG(loc_db)
            asmcfg_single.add_block(block)
            ircfg = lifter.new_ircfg_from_asmcfg(asmcfg_single)
            sb = SymbolicExecutionEngine(lifter)
            sb.set_state(state)
            irblock = ircfg.blocks[block.loc_key]
            assignblks = irblock.assignblks

            if is_call and call_mode != "fallthrough":
                # The call instruction in miasm's lifter pushes a return
                # address and updates RSP/RIP.  When we continue at the
                # caller's return address (i.e. after the callee returned),
                # those side effects are no longer present.  Apply only the
                # instructions preceding the call.
                if assignblks and assignblks[-1].instr is last:
                    for assignblk in assignblks[:-1]:
                        sb.eval_updt_assignblk(assignblk)
                else:
                    for assignblk in assignblks[:-1]:
                        sb.eval_updt_assignblk(assignblk)
                dst = None
            else:
                dst = sb.eval_updt_irblock(irblock)
            new_state = sb.get_state()
        except Exception as exc:
            logger.debug("Cannot lift block 0x%x: %s", addr, exc)
            new_state = state

        next_addrs = [int(n) for n in nexts if n is not None]

        if is_call:
            stats["calls"] += 1
            if call_mode == "stop":
                next_addrs = []
        elif is_jcc and isinstance(dst, m2_expr.ExprCond):
            cond_value = None
            if dst.cond.is_int():
                cond_value = int(dst.cond) != 0
                stats["resolved"] += 1
            else:
                cond_value = _condition_value(dst.cond)
                if cond_value is not None:
                    stats["resolved"] += 1
                    stats["resolved_kb"] += 1

            if cond_value is not None:
                chosen = _get_offset(loc_db, dst.src1 if cond_value else dst.src2)
                next_addrs = [chosen] if chosen is not None else []
            else:
                stats["unresolved"] += 1
                if unknown_policy == "fallthrough":
                    chosen = _get_offset(loc_db, dst.src2)
                    if chosen is not None:
                        next_addrs = [chosen]
                elif unknown_policy == "taken":
                    chosen = _get_offset(loc_db, dst.src1)
                    if chosen is not None:
                        next_addrs = [chosen]
        elif is_jcc and dst is not None and dst.is_int():
            chosen = _get_offset(loc_db, dst)
            if chosen is not None:
                next_addrs = [chosen]
                stats["resolved"] += 1

        edges[addr] = next_addrs
        for nxt in next_addrs:
            if nxt not in seen:
                todo.append((nxt, new_state, addr))

    # Keep only edges whose target was decoded and included in the CFG.
    valid_addrs = set(blocks_by_addr)
    for addr in list(edges):
        edges[addr] = [x for x in edges[addr] if x in valid_addrs]

    asmcfg = AsmCFG(loc_db)
    for addr in ordered:
        block = blocks_by_addr[addr]
        chosen_offsets = set(edges.get(addr, []))
        new_constraints = []
        seen_locs = set()
        for constraint in block.bto:
            offset = loc_db.get_location_offset(constraint.loc_key)
            if offset in chosen_offsets and constraint.loc_key not in seen_locs:
                new_constraints.append(constraint)
                seen_locs.add(constraint.loc_key)
        # If a successor is not represented in the original constraints
        # (unlikely), synthesize a c_to edge for it.
        for offset in chosen_offsets:
            if offset is None:
                continue
            loc_key = loc_db.get_or_create_offset_location(offset)
            if loc_key in seen_locs:
                continue
            new_constraints.append(AsmConstraint(loc_key, AsmConstraint.c_to))
            seen_locs.add(loc_key)
        block.bto = set(new_constraints)
        asmcfg.add_block(block)
    asmcfg.rebuild_edges()

    stats["blocks"] = len(ordered)
    logger.debug(
        "Symbolic CFG 0x%x: blocks=%d resolved=%d (kb=%d) unresolved=%d calls=%d bad=%d",
        start_addr, stats["blocks"], stats["resolved"], stats["resolved_kb"],
        stats["unresolved"], stats["calls"], stats["bad"],
    )
    # Expose stats to callers/tests without changing AsmCFG's public API.
    asmcfg.symbolic_cfg_stats = stats
    asmcfg.symbolic_cfg_edges = edges
    asmcfg.symbolic_cfg_parents = parents
    return asmcfg
