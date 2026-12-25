import itertools
from typing import Optional, Union

import miasm.arch.x86.arch as x86_arch
import miasm.expression.expression as m2_expr
from miasm.core.asmblock import AsmCFG, AsmBlock, disasmEngine
from miasm.core.cpu import instruction
from miasm.core.interval import interval
from miasm.ir.symbexec import SymbolicExecutionEngine

from themida_unmutate.cfg_builder import build_asmcfg
from themida_unmutate.logging import logger
from themida_unmutate.miasm_utils import MiasmContext, MiasmFunctionInterval, expr_int_to_int

# AMD64
AMD64_PTR_SIZE = 64
AMD64_SLICES_MAPPING = {v: k for k, v in x86_arch.replace_regs64.items()}
AMD64_SP_REG = "RSP"
AMD64_IP_REG = "RIP"
# X86
X86_PTR_SIZE = 32
X86_SLICES_MAPPING = {v: k for k, v in x86_arch.replace_regs32.items()}
X86_SP_REG = "ESP"
X86_IP_REG = "EIP"
X86_BINARY_OPS_MAPPING = {
    "+": "ADD",
    "&": "AND",
    "|": "OR",
    "^": "XOR",
    "a>>": "SAR",
    ">>": "SHR",
    "<<": "SHL",
    ">>>": "ROR",
    "<<<": "ROL",
}

MiasmIRAssignment = tuple[m2_expr.Expr, m2_expr.Expr]


def disassemble_and_simplify_functions(
        miasm_ctx: MiasmContext, mutated_func_addrs: list[int]) -> list[tuple[int, AsmCFG, MiasmFunctionInterval]]:
    """
    Disassemble mutated functions, simplify their `AsmCFG` and return them.
    """
    # Iterate through functions, disassemble and simplify them
    simplified_func_asmcfgs: list[tuple[int, AsmCFG, MiasmFunctionInterval]] = []
    for mutated_code_addr in mutated_func_addrs:
        logger.info("Simplifying function at 0x%x..." % mutated_code_addr)

        # Disassemble function with symbolic branch pruning
        asm_cfg = build_asmcfg(miasm_ctx, mutated_code_addr)
        # Compute function's interval (this is needed when rewriting the binary
        # in-place)
        original_func_interval: MiasmFunctionInterval = interval(blk.get_range() for blk in asm_cfg.blocks)

        # Lift assembly to IR.  Lift blocks individually so that a block
        # containing an instruction unsupported by miasm's lifter (often a
        # decoy block reached by a noise branch) does not abort the whole
        # function; such a block is kept as is.
        def _is_conditional_branch(line) -> bool:
            tokens = str(line).split() if str(line).strip() else []
            mnemonic = tokens[0].upper() if tokens else ""
            if "." in mnemonic:
                mnemonic = mnemonic.split(".")[0]
            if mnemonic in ("JMP", "JMPF", "CALL"):
                return False
            return (mnemonic.startswith("J") or mnemonic.startswith("LOOP") or
                    mnemonic in ("JCXZ", "JECXZ", "JRCXZ"))

        flag_summaries = {}
        ir_blocks = {}
        for asm_block_for_ir in asm_cfg.blocks:
            last_line = asm_block_for_ir.lines[-1] if asm_block_for_ir.lines else None
            is_conditional_branch = (last_line is not None and
                                     _is_conditional_branch(last_line))
            single_asmcfg = AsmCFG(miasm_ctx.loc_db)
            single_asmcfg.add_block(asm_block_for_ir)
            try:
                single_ircfg = miasm_ctx.lifter.new_ircfg_from_asmcfg(single_asmcfg)
            except Exception as exc:
                flag_summaries[asm_block_for_ir.loc_key] = None
                if is_conditional_branch:
                    logger.debug("Block %s ends with conditional branch; keeping as is",
                                 asm_block_for_ir.loc_key)
                else:
                    logger.warning("Cannot lift block %s (%s); keeping it as is",
                                   asm_block_for_ir.loc_key, exc)
                continue
            if is_conditional_branch:
                # Unresolved conditional branches still depend on the flags
                # produced inside the block; the simplifier strips flags, so
                # keep such blocks untouched (resolved branches are already
                # replaced with unconditional JMP in the CFG builder).
                if len(single_ircfg.blocks) == 1:
                    flag_summaries[asm_block_for_ir.loc_key] = \
                        _ir_block_flag_sequence(next(iter(single_ircfg.blocks.values())))
                else:
                    flag_summaries[asm_block_for_ir.loc_key] = \
                        _conservative_ircfg_flag_summary(single_ircfg)
                logger.debug("Block %s ends with conditional branch; keeping as is",
                             asm_block_for_ir.loc_key)
                continue
            if len(single_ircfg.blocks) > 1:
                # Miasm splits the IR of instructions such as CMOVcc,
                # variable-count shifts/rotates, DIV/IDIV or string ops into
                # extra IR blocks with an internal branch.  The simple
                # single-instruction simplifier below only looks at the entry
                # IR block and would lose the rest of the asm block, so keep
                # such blocks untouched.
                flag_summaries[asm_block_for_ir.loc_key] = \
                    _conservative_ircfg_flag_summary(single_ircfg)
                logger.debug("Block %s has a split IR (%d blocks); keeping as is",
                             asm_block_for_ir.loc_key, len(single_ircfg.blocks))
                continue
            single_ir_block = next(iter(single_ircfg.blocks.values()))
            flag_summaries[asm_block_for_ir.loc_key] = \
                _ir_block_flag_sequence(single_ir_block)
            ir_blocks.update(single_ircfg.blocks)
        live_out_flags = _compute_live_out_flags(asm_cfg, flag_summaries)

        # Process IR basic blocks
        for loc_key, ir_block in ir_blocks.items():
            logger.debug("%s:" % str(loc_key))
            asm_block = asm_cfg.loc_key_to_block(loc_key)
            if asm_block is None:
                # Some instructions such `idiv` generate multiple IR basic blocks from a single asm instruction, so we
                # skip these
                continue

            original_lines = list(asm_block.lines)
            try:
                relevant_assignblks = ir_block.assignblks[:-1]
                relevant_blk_count = len(relevant_assignblks)
                # No relevant instruction
                # -> unmutated, branching instruction -> keep as is
                if relevant_blk_count == 0:
                    logger.debug(ir_block.assignblks[0].instr)
                    continue

                # Only 1 or 2 relevant instructions
                # -> unmutated, no junk code -> no action needed -> keep first instruction as is
                if relevant_blk_count <= 2:
                    logger.debug(ir_block.assignblks[0].instr)
                    relocatable_instr = fix_rip_relative_instruction(miasm_ctx, asm_cfg, ir_block.assignblks[0].instr)
                    asm_block.lines[0] = relocatable_instr
                    continue

                reference_sb = SymbolicExecutionEngine(miasm_ctx.lifter)
                for assign_block in relevant_assignblks:
                    reference_sb.eval_updt_assignblk(assign_block)
                    # Forget dead stack slots
                    reference_sb.del_mem_above_stack(miasm_ctx.lifter.sp)

                live_flags = live_out_flags.get(loc_key, frozenset())
                reference_flag_state = (_capture_flag_state(reference_sb)
                                        if live_flags else {})

                def accept_simplified(candidate_instr) -> bool:
                    if live_flags and not _instruction_preserves_live_flags(
                            miasm_ctx, candidate_instr,
                            reference_flag_state, live_flags):
                        return False
                    relocatable = fix_rip_relative_instruction(
                        miasm_ctx, asm_cfg, candidate_instr)
                    asm_block.lines = [relocatable, asm_block.lines[-1]]
                    return True

                # Strip FLAGS register (as these are trashed by the mutation)
                strip_sym_flags(reference_sb)

                # More than 2 instructions but a single instruction replicates the symbolic state
                #   -> unmutated, junk code inserted -> keep the one instruction as is
                block_simplified = False
                for assignblk_subset in itertools.combinations(relevant_assignblks, 1):
                    sb = SymbolicExecutionEngine(miasm_ctx.lifter)

                    for assign_block in assignblk_subset:
                        sb.eval_updt_assignblk(assign_block)
                    reference_sb.del_mem_above_stack(miasm_ctx.lifter.sp)

                    # Check if instruction replicates the symbolic state
                    if reference_sb.get_state() == sb.get_state():
                        accepted = True
                        for a in assignblk_subset:
                            logger.debug(a.instr)
                            if not accept_simplified(a.instr):
                                accepted = False
                        if accepted:
                            block_simplified = True
                            break
                if block_simplified:
                    continue

                # More than 2 instructions but no single instruction replicates the symbolic state
                #   -> mutated, junk code inserted -> try to "synthetize" instruction manually
                modified_variables = dict(reference_sb.modified())
                match len(modified_variables):
                # No assignment block: RET, JMP
                    case 0:
                        # Keep only the last instruction
                        logger.debug(asm_block.lines[-1])
                        asm_block.lines = [asm_block.lines[-1]]
                        continue

                    # 1 assignment block: MOV, XCHG, n-ary operators
                    case 1:
                        ir_assignment = next(iter(modified_variables.items()))
                        dst, value = normalize_ir_assigment(miasm_ctx, ir_assignment)
                        match type(value):
                            case m2_expr.ExprId | m2_expr.ExprMem | m2_expr.ExprInt | m2_expr.ExprSlice:
                                # Assignation
                                # -> MOV
                                match type(dst):
                                    case m2_expr.ExprId | m2_expr.ExprMem | m2_expr.ExprSlice:
                                        original_instr = handle_mov(miasm_ctx, dst, value)
                                        if original_instr is not None and accept_simplified(original_instr):
                                            continue

                            case m2_expr.ExprOp:
                                # N-ary operation on native-size registers
                                # -> ADD/SUB/INC/DEC/AND/OR/XOR/NEG/NOT/ROL/ROR/SAR/SHL/SHR
                                original_instr = handle_nary_op(miasm_ctx, dst, value)
                                if original_instr is not None and accept_simplified(original_instr):
                                    continue

                            case m2_expr.ExprCompose:
                                # MOV, XCHG on single register or n-ary operation on lower-sized registers
                                original_instr = handle_compose(miasm_ctx, dst, value)
                                if original_instr is not None and accept_simplified(original_instr):
                                    continue

                    # 2 assignment blocks
                    # -> PUSH, POP, XCHG, `SUB RSP, X`
                    case 2:
                        modified_variables_iter = iter(modified_variables.items())
                        assignblk1 = next(modified_variables_iter)
                        assignblk2 = next(modified_variables_iter)

                        # PUSH
                        original_instr = handle_push(miasm_ctx, assignblk1, assignblk2)
                        if original_instr is not None and accept_simplified(original_instr):
                            continue
                        # POP
                        original_instr = handle_pop(miasm_ctx, assignblk1, assignblk2)
                        if original_instr is not None and accept_simplified(original_instr):
                            continue
                        # XCHG
                        original_instr = handle_xchg(miasm_ctx, assignblk1, assignblk2)
                        if original_instr is not None and accept_simplified(original_instr):
                            continue

                        # `SUB RSP, X`
                        original_instr = handle_sub_rsp(miasm_ctx, modified_variables)
                        if original_instr is not None and accept_simplified(original_instr):
                            continue

                    # More than 2 assignment blocks
                    # -> `SUB RSP, X`
                    case _:
                        original_instr = handle_sub_rsp(miasm_ctx, modified_variables)
                        if original_instr is not None and accept_simplified(original_instr):
                            continue

                logger.debug(modified_variables)
                folded_lines = try_fold_constant_runs(
                    miasm_ctx, asm_block, ir_block, live_flags=live_flags)
                if folded_lines is not None:
                    asm_block.lines = folded_lines
                    continue
                dead_free_lines = try_eliminate_dead_instructions(
                    miasm_ctx, asm_block, ir_block, live_flags=live_flags)
                if dead_free_lines is not None:
                    asm_block.lines = dead_free_lines
                    folded_lines = try_fold_constant_runs(
                        miasm_ctx, asm_block, ir_block, live_flags=live_flags)
                    if folded_lines is not None:
                        asm_block.lines = folded_lines
                    else:
                        logger.debug("Removed dead instructions; block kept partially simplified")
                    continue
                block_offset = miasm_ctx.loc_db.get_location_offset(asm_block.loc_key)
                logger.warning(
                    "Unsupported instruction or unmutated block found at 0x%x. "
                    "Block will be kept as is.",
                    block_offset if block_offset is not None else 0,
                )

            except Exception as exc:
                logger.warning("Cannot simplify block %s (%s); keeping it as is",
                               asm_block.loc_key, exc)
                asm_block.lines = original_lines

        simplified_func_asmcfgs.append((mutated_code_addr, asm_cfg, original_func_interval))

    return simplified_func_asmcfgs


_ASM_PREFIXES = {"REP", "REPE", "REPZ", "REPNE", "REPNZ", "LOCK",
                 "XACQUIRE", "XRELEASE"}
_GP_STATE_NAMES = {
    "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP",
    "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
    "EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP",
}
_FLAG_STATE_NAMES = {
    "cf", "pf", "af", "zf", "sf", "nf", "tf", "i_f", "if_", "df", "of",
    "iopl_f", "nt", "rf", "vm", "ac", "vif", "vip", "i_d",
    "exception_flags", "RIP", "EIP", "IRDst",
}
_FLAG_READER_PREFIXES = ("SET", "CMOV", "ADC", "SBB", "RCL", "RCR")
_FLAG_READER_MNEMONICS = {"PUSHFQ", "PUSHF", "LAHF", "CMC", "INTO"}


def _asm_line_mnemonic(line) -> str:
    for token in str(line).split():
        mnemonic = token.upper().split(".")[0]
        if mnemonic in _ASM_PREFIXES:
            continue
        return mnemonic
    return ""


def _asm_line_reads_flags(line) -> bool:
    mnemonic = _asm_line_mnemonic(line)
    if not mnemonic:
        return False
    if mnemonic in ("JMP", "JMPF", "CALL", "RET", "RETN", "RETF",
                    "RETFQ", "RETFD", "NOP"):
        return False
    if mnemonic.startswith("J") or mnemonic.startswith("LOOP"):
        return True
    if mnemonic in _FLAG_READER_MNEMONICS:
        return True
    return mnemonic.startswith(_FLAG_READER_PREFIXES)


def _changed_state_keys(before: dict, after: dict) -> list:
    return [key for key in set(before) | set(after)
            if before.get(key) != after.get(key)]


_FLAG_VAR_NAMES = frozenset(_FLAG_STATE_NAMES - {"RIP", "EIP", "IRDst"})


def _collect_flag_names(expr, out: set) -> None:
    if isinstance(expr, m2_expr.ExprId):
        if expr.name in _FLAG_VAR_NAMES:
            out.add(expr.name)
        return
    if isinstance(expr, m2_expr.ExprCond):
        _collect_flag_names(expr.cond, out)
        _collect_flag_names(expr.src1, out)
        _collect_flag_names(expr.src2, out)
        return
    if isinstance(expr, m2_expr.ExprSlice):
        _collect_flag_names(expr.arg, out)
        return
    if isinstance(expr, m2_expr.ExprMem):
        _collect_flag_names(expr.ptr, out)
        return
    for arg in getattr(expr, "args", ()):
        _collect_flag_names(arg, out)


def _ir_block_flag_sequence(ir_block) -> list:
    """Return [(reads, writes), ...] flag summaries in instruction order."""
    groups = {}
    order = []
    for assignblk in getattr(ir_block, "assignblks", []):
        instr = getattr(assignblk, "instr", None)
        key = id(instr)
        if key not in groups:
            groups[key] = []
            order.append(instr)
        groups[key].append(assignblk)
    sequence = []
    for instr in order:
        reads, writes = set(), set()
        for assignblk in groups[id(instr)]:
            for dst, src in assignblk.items():
                if dst == src:
                    continue
                _collect_flag_names(dst, writes)
                _collect_flag_names(src, reads)
        sequence.append((frozenset(reads), frozenset(writes)))
    return sequence


def _conservative_ircfg_flag_summary(ircfg) -> list:
    """For blocks with split IR (kept as-is by the simplifier) return a
    single pseudo-instruction summary: all flags referenced anywhere in the
    IR are considered read, and no flag is considered killed.
    """
    reads = set()
    for ir_block in ircfg.blocks.values():
        for assignblk in getattr(ir_block, "assignblks", []):
            for dst, src in assignblk.items():
                if dst == src:
                    continue
                _collect_flag_names(dst, reads)
                _collect_flag_names(src, reads)
    return [(frozenset(reads), frozenset())]


def _compute_live_out_flags(asm_cfg, flag_summaries: dict) -> dict:
    """Backward liveness of CPU flags over the AsmCFG.

    Blocks whose summary is None (split IR, unlifted, unresolved branch)
    are kept as-is by the simplifier; conservatively assume they read all
    flags at entry, so predecessors never drop flags they produce.
    """
    blocks = list(asm_cfg.blocks)
    block_keys = {b.loc_key for b in blocks}
    successors = {}
    predecessors = {k: [] for k in block_keys}
    for block in blocks:
        succ = [s for s in asm_cfg.successors(block.loc_key)
                if s in block_keys]
        successors[block.loc_key] = succ
        for s in succ:
            predecessors[s].append(block.loc_key)

    live_in = {k: frozenset() for k in block_keys}
    live_out = {k: frozenset() for k in block_keys}
    work = list(block_keys)
    queued = set(work)
    while work:
        key = work.pop()
        queued.discard(key)
        new_out = frozenset().union(
            *(live_in[s] for s in successors[key])) if successors[key] \
            else frozenset()
        summary = flag_summaries.get(key)
        if summary is None:
            new_in = frozenset(_FLAG_VAR_NAMES)
        else:
            live = set(new_out)
            for reads, writes in reversed(summary):
                live -= writes
                live |= reads
            new_in = frozenset(live)
        live_out[key] = new_out
        if new_in != live_in[key]:
            live_in[key] = new_in
            for pred in predecessors[key]:
                if pred not in queued:
                    work.append(pred)
                    queued.add(pred)
    return live_out


def _capture_flag_state(sb: SymbolicExecutionEngine) -> dict:
    state = {}
    for key, value in sb.get_state().symbols.items():
        if isinstance(key, m2_expr.ExprId) and key.name in _FLAG_VAR_NAMES:
            state[key.name] = value
    return state


def _instruction_preserves_live_flags(miasm_ctx: MiasmContext,
                                      instr: instruction,
                                      reference_flags: dict,
                                      live_flags) -> bool:
    if not live_flags:
        return True
    try:
        loc_key = miasm_ctx.loc_db.add_location()
        candidate_block = AsmBlock(miasm_ctx.loc_db, loc_key)
        candidate_block.lines = [instr]
        candidate_cfg = AsmCFG(miasm_ctx.loc_db)
        candidate_cfg.add_block(candidate_block)
        candidate_ir = miasm_ctx.lifter.new_ircfg_from_asmcfg(candidate_cfg)
        if len(candidate_ir.blocks) != 1:
            return False
        candidate_ir_block = next(iter(candidate_ir.blocks.values()))
        sb = SymbolicExecutionEngine(miasm_ctx.lifter)
        for assignblk in candidate_ir_block.assignblks:
            sb.eval_updt_assignblk(assignblk)
        candidate_flags = _capture_flag_state(sb)
    except Exception:
        return False
    for name in live_flags:
        default = m2_expr.ExprId(name, 1)
        if candidate_flags.get(name, default) != \
                reference_flags.get(name, default):
            return False
    return True


def try_fold_constant_runs(miasm_ctx: MiasmContext, asm_block: AsmBlock,
                           ir_block, live_flags=frozenset()) -> Optional[list]:
    """Replace runs of instructions that compute a constant in one GP
    register with a single `MOV reg, const`.

    The block must not end with a conditional branch (those are already kept
    untouched) and no instruction after the folded run may read flags, so
    dropping flag effects of the original sequence is safe.
    """
    lines = list(asm_block.lines)
    if len(lines) < 4:
        return None
    if lines and _asm_line_reads_flags(lines[-1]) and \
            _asm_line_mnemonic(lines[-1]).startswith("J"):
        return None

    assignblks = list(getattr(ir_block, "assignblks", []))
    groups = {}
    for assignblk in assignblks:
        instr = getattr(assignblk, "instr", None)
        if instr is None:
            continue
        groups.setdefault(id(instr), []).append(assignblk)

    line_flag_writes = {}
    for line in lines:
        writes = set()
        for assignblk in groups.get(id(line), ()):
            for dst, src in assignblk.items():
                if dst == src:
                    continue
                _collect_flag_names(dst, writes)
        line_flag_writes[id(line)] = frozenset(writes)

    prefix = lines[:-1]
    for line in prefix:
        if id(line) not in groups:
            # Cannot map every prefix instruction to IR assignments; skip.
            return None

    try:
        sb = SymbolicExecutionEngine(miasm_ctx.lifter)
        states = [dict(sb.get_state())]
        for line in prefix:
            for assignblk in groups[id(line)]:
                sb.eval_updt_assignblk(assignblk)
            states.append(dict(sb.get_state()))
    except Exception:
        return None

    new_prefix = []
    changed_any = False
    i = 0
    n = len(prefix)
    while i < n:
        target = None
        best_end = None
        best_value = None
        for j in range(i, n):
            changed = _changed_state_keys(states[j], states[j + 1])
            new_target = None
            valid = True
            for key in changed:
                if not isinstance(key, m2_expr.ExprId):
                    valid = False
                    break
                if key.name in _FLAG_STATE_NAMES:
                    continue
                if key.name in _GP_STATE_NAMES:
                    if key.name in ("RSP", "ESP"):
                        valid = False
                        break
                    if new_target is None:
                        new_target = key.name
                    elif new_target != key.name:
                        valid = False
                        break
                else:
                    valid = False
                    break
            if not valid:
                break
            if new_target is None:
                if target is None:
                    break
            else:
                if target is None:
                    target = new_target
                elif target != new_target:
                    break
            if target is None:
                continue
            value = states[j + 1].get(m2_expr.ExprId(target, 64))
            if j > i and isinstance(value, m2_expr.ExprInt):
                if any(_asm_line_reads_flags(line) for line in lines[j + 1:]):
                    continue
                best_end = j
                best_value = int(value)

        if best_end is not None and live_flags:
            changed = _changed_state_keys(states[i], states[best_end + 1])
            changed_flag_names = {
                key.name for key in changed
                if isinstance(key, m2_expr.ExprId) and
                key.name in _FLAG_VAR_NAMES}
            changed_live = changed_flag_names & set(live_flags)
            if changed_live:
                covered = set()
                for line in lines[best_end + 1:]:
                    covered |= line_flag_writes.get(id(line), frozenset())
                if not changed_live <= covered:
                    best_end = None
                    best_value = None

        if best_end is not None:
            orig_len = sum((line.l or 0) for line in prefix[i:best_end + 1])
            new_instr = handle_mov(miasm_ctx, m2_expr.ExprId(target, 64),
                                   m2_expr.ExprInt(best_value, 64))
            if new_instr is not None:
                try:
                    candidates = miasm_ctx.mdis.arch.asm(new_instr, miasm_ctx.loc_db)
                    new_len = min(len(c) for c in candidates) if candidates else 0
                except Exception:
                    new_len = 0
                if new_len and (orig_len == 0 or new_len <= orig_len):
                    new_prefix.append(new_instr)
                    changed_any = True
                    i = best_end + 1
                    continue
        new_prefix.append(prefix[i])
        i += 1

    if not changed_any:
        return None
    return new_prefix + [lines[-1]]


def _normalized_block_state(sb: SymbolicExecutionEngine, live_flags) -> dict:
    normalized = {}
    for key, value in sb.get_state().symbols.items():
        if key == value:
            continue
        if isinstance(key, m2_expr.ExprId):
            if key.name in _FLAG_VAR_NAMES:
                if key.name not in live_flags:
                    continue
            elif key.name in ("RIP", "EIP", "IRDst"):
                continue
        normalized[key] = value
    return normalized


def try_eliminate_dead_instructions(miasm_ctx: MiasmContext, asm_block: AsmBlock,
                                    ir_block, live_flags=frozenset()) -> Optional[list]:
    """Remove prefix instructions that have no effect on the block's final
    state (registers, memory and live-out flags), one at a time.
    """
    lines = list(asm_block.lines)
    if len(lines) < 2:
        return None
    prefix, terminator = lines[:-1], lines[-1]
    groups = {}
    for assignblk in getattr(ir_block, "assignblks", []):
        instr = getattr(assignblk, "instr", None)
        if instr is None:
            continue
        groups.setdefault(id(instr), []).append(assignblk)
    for line in prefix:
        if id(line) not in groups:
            return None

    def eval_lines(current_lines):
        sb = SymbolicExecutionEngine(miasm_ctx.lifter)
        for line in current_lines:
            for assignblk in groups[id(line)]:
                sb.eval_updt_assignblk(assignblk)
        return _normalized_block_state(sb, live_flags)

    try:
        reference = eval_lines(prefix)
    except Exception:
        return None

    current = list(prefix)
    removed_any = False
    index = 0
    while index < len(current):
        trial = current[:index] + current[index + 1:]
        try:
            trial_state = eval_lines(trial)
        except Exception:
            trial_state = None
        if trial_state == reference:
            current = trial
            removed_any = True
        else:
            index += 1

    if not removed_any:
        return None
    return current + [terminator]


def strip_sym_flags(symex: SymbolicExecutionEngine) -> None:
    symex.apply_change(m2_expr.ExprId("zf", 1), m2_expr.ExprId("zf", 1))
    symex.apply_change(m2_expr.ExprId("nf", 1), m2_expr.ExprId("nf", 1))
    symex.apply_change(m2_expr.ExprId("pf", 1), m2_expr.ExprId("pf", 1))
    symex.apply_change(m2_expr.ExprId("cf", 1), m2_expr.ExprId("cf", 1))
    symex.apply_change(m2_expr.ExprId("of", 1), m2_expr.ExprId("of", 1))
    symex.apply_change(m2_expr.ExprId("af", 1), m2_expr.ExprId("af", 1))


def handle_mov(
    miasm_ctx: MiasmContext,
    dst: m2_expr.Expr,
    value: Union[m2_expr.ExprId, m2_expr.ExprMem, m2_expr.ExprInt, m2_expr.ExprSlice],
    zero_extended: bool = False,
) -> Optional[instruction]:
    if zero_extended:
        # Note(ergrelet): in x86, MOVZX only takes r/m8 and r/m16 operands
        if value.size <= 16:
            original_instr_str = f"MOVZX {ir_to_asm_str(dst)}, {ir_to_asm_str(value)}"
        else:
            # For other sizes, we simply use MOV and use a subregister as the destination
            if value.is_slice() and value.start == 0:
                dst = m2_expr.ExprSlice(dst, value.start, value.stop)
            original_instr_str = f"MOV {ir_to_asm_str(dst)}, {ir_to_asm_str(value)}"
    else:
        original_instr_str = f"MOV {ir_to_asm_str(dst)}, {ir_to_asm_str(value)}"
    original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db, miasm_ctx.mdis.attrib)
    logger.debug(original_instr)
    return original_instr


def handle_nary_op(miasm_ctx: MiasmContext, dst: m2_expr.Expr, op_expr: m2_expr.ExprOp) -> Optional[instruction]:
    match op_expr.op:
    # ADD, SUB, INC, DEC, NEG (we treat this separately from other binary operations)
    # Note(ergrelet): SUB is lifted as ADD(VAL1, -VAL2), NEG is lifted as ADD(0, -VAL)
        case "+":
            return handle_add_operation(miasm_ctx, dst, op_expr)
        # AND, OR, XOR, NOT, SAR, SHR, SHL, ROR, ROL
        # Note(ergrelet): NOT is lifted as XOR(VAL, -1)
        case "&" | "|" | "^" | "a>>" | ">>" | "<<" | ">>>" | "<<<":
            return handle_binary_operation(miasm_ctx, dst, op_expr)
        case _:
            return None


def handle_compose(miasm_ctx: MiasmContext, dst: m2_expr.Expr,
                   compose_expr: m2_expr.ExprCompose) -> Optional[instruction]:
    inner_value_expr = compose_expr.args[0]

    # Match exprs of the form: '{RAX[0:32] + 0x1 0 32, 0x0 32 64}' (zero extension)
    is_zero_extension = len(compose_expr.args) == 2 and \
        compose_expr.args[1].is_int() and compose_expr.args[1].arg == 0
    # Match exprs of the form: '{RDX[0:8] + 0x1 0 8, RDX[8:64] 8 64}' (subregister)
    is_subregister_assign = len(compose_expr.args) == 2 and \
        compose_expr.args[1].is_slice() and \
        compose_expr.args[1].arg.is_id() and dst == compose_expr.args[1].arg
    if is_zero_extension or is_subregister_assign:
        match type(inner_value_expr):
            case m2_expr.ExprSlice:
                return handle_mov(miasm_ctx, dst, inner_value_expr, is_zero_extension)
            case m2_expr.ExprOp:
                return handle_nary_op(miasm_ctx, dst, inner_value_expr)

    # Handle XCHG cases where DST and SRC are subregisters of the same register
    # Match exprs of the form: '{RCX[8:16] 0 8, RCX[0:8] 8 16, RCX[16:64] 16 64}' (subregister swap)
    is_subregister_swap = len(compose_expr.args) == 3 and \
        all(map(lambda expr: expr.is_slice() and expr.arg.is_id() and expr.arg == dst,
                compose_expr.args))
    if is_subregister_swap:
        compose_lower_part, compose_mid_part, _ = compose_expr.args
        # 8-bit subregisters swap
        if compose_lower_part.size == compose_mid_part.size == 8:
            return handle_xchg(miasm_ctx, (compose_lower_part, compose_mid_part),
                               (compose_mid_part, compose_lower_part))

    return None


def handle_add_operation(miasm_ctx: MiasmContext, dst: m2_expr.Expr, op_expr: m2_expr.ExprOp) -> Optional[instruction]:
    lhs = op_expr.args[0]
    rhs = op_expr.args[1]

    # Sub
    if rhs.is_op() and rhs.op == "-":
        if len(rhs.args) == 1 and not rhs.args[0].is_op():
            # DST = DST + (-RHS)
            if dst == lhs:
                original_instr_str = f"SUB {ir_to_asm_str(dst)}, {ir_to_asm_str(rhs.args[0])}"
                original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                                miasm_ctx.mdis.attrib)
                logger.debug(original_instr)
                return original_instr
            # DST = DST[0:XX] + (-RHS)
            if is_a_slice_of(lhs, dst):
                dst = m2_expr.ExprSlice(dst, lhs.start, lhs.stop)
                original_instr_str = f"SUB {ir_to_asm_str(dst)}, {ir_to_asm_str(rhs.args[0])}"
                original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                                miasm_ctx.mdis.attrib)
                logger.debug(original_instr)
                return original_instr

    # Sub
    if lhs.is_op() and lhs.op == "-":
        if len(lhs.args) == 1 and not lhs.args[0].is_op():
            # DST = (-LHS) + DST
            if dst == rhs:
                original_instr_str = f"SUB {ir_to_asm_str(dst)}, {ir_to_asm_str(lhs.args[0])}"
                original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                                miasm_ctx.mdis.attrib)
                logger.debug(original_instr)
                return original_instr
            # DST = (-LHS) + DST[0:XX]
            if is_a_slice_of(rhs, dst):
                dst = m2_expr.ExprSlice(dst, rhs.start, rhs.stop)
                original_instr_str = f"SUB {ir_to_asm_str(dst)}, {ir_to_asm_str(lhs.args[0])}"
                original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                                miasm_ctx.mdis.attrib)
                logger.debug(original_instr)
                return original_instr

    # TODO: handle NEG?

    # Add (regular binary operations)
    return handle_binary_operation(miasm_ctx, dst, op_expr)


def handle_binary_operation(miasm_ctx: MiasmContext, dst: m2_expr.Expr,
                            op_expr: m2_expr.ExprOp) -> Optional[instruction]:
    op_asm_str = X86_BINARY_OPS_MAPPING.get(op_expr.op)
    if op_asm_str is None:
        # Unsupported operation
        return None

    lhs = op_expr.args[0]
    rhs = op_expr.args[1]
    if not lhs.is_op() and not rhs.is_op():
        # DST = OP(DST, RHS)
        if dst == lhs:
            original_instr_str = f"{op_asm_str} {ir_to_asm_str(dst)}, {ir_to_asm_str(rhs)}"
            original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                            miasm_ctx.mdis.attrib)
            logger.debug(original_instr)
            return original_instr
        # DST = OP(LHS, DST)
        if dst == rhs:
            original_instr_str = f"{op_asm_str} {ir_to_asm_str(dst)}, {ir_to_asm_str(lhs)}"
            original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                            miasm_ctx.mdis.attrib)
            logger.debug(original_instr)
            return original_instr
        # DST = OP(DST[0:XX], RHS)
        if is_a_slice_of(lhs, dst):
            dst = m2_expr.ExprSlice(dst, lhs.start, lhs.stop)
            original_instr_str = f"{op_asm_str} {ir_to_asm_str(dst)}, {ir_to_asm_str(rhs)}"
            original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                            miasm_ctx.mdis.attrib)
            logger.debug(original_instr)
            return original_instr
        # DST = OP(LHS, DST[0:XX])
        if is_a_slice_of(rhs, dst):
            dst = m2_expr.ExprSlice(dst, rhs.start, rhs.stop)
            original_instr_str = f"{op_asm_str} {ir_to_asm_str(dst)}, {ir_to_asm_str(lhs)}"
            original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                            miasm_ctx.mdis.attrib)
            logger.debug(original_instr)
            return original_instr

    return None


def handle_xchg(miasm_ctx: MiasmContext, ir_assignment1: MiasmIRAssignment,
                ir_assignment2: MiasmIRAssignment) -> Optional[instruction]:
    norm_assignment1 = normalize_ir_assigment(miasm_ctx, ir_assignment1)
    norm_assignment2 = normalize_ir_assigment(miasm_ctx, ir_assignment2)

    # Handle most XCHG cases where DST and SRC are swapped and aren't part of
    # the same register
    if norm_assignment1[0] == norm_assignment2[1] and \
            norm_assignment2[0] == norm_assignment1[1]:
        original_instr_str = f"XCHG {ir_to_asm_str(norm_assignment2[0])}, {ir_to_asm_str(norm_assignment2[1])}"
        original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                        miasm_ctx.mdis.attrib)
        logger.debug(original_instr)
        return original_instr

    return None


def handle_push(miasm_ctx: MiasmContext, ir_assignment1: MiasmIRAssignment,
                ir_assignment2: MiasmIRAssignment) -> Optional[instruction]:
    _, SP_REG, PTR_SIZE = get_constants_for_architecture(miasm_ctx.arch)

    MAX_USIZE = 2**PTR_SIZE
    rsp_decrement_op = m2_expr.ExprOp("+", m2_expr.ExprId(SP_REG, PTR_SIZE),
                                      m2_expr.ExprInt(MAX_USIZE - (PTR_SIZE // 8), PTR_SIZE))
    is_rsp_decremented = ir_assignment1[1] == rsp_decrement_op
    is_dst1_rsp = ir_assignment1[0].is_id() and ir_assignment1[0].name == SP_REG
    is_dst2_on_stack = ir_assignment2[0].is_mem() and \
                       ir_assignment2[0].ptr == rsp_decrement_op

    if is_dst1_rsp and is_rsp_decremented and is_dst2_on_stack:
        original_instr_str = f"PUSH {ir_to_asm_str(ir_assignment2[1])}"
        original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                        miasm_ctx.mdis.attrib)
        logger.debug(original_instr)
        return original_instr

    return None


def handle_pop(miasm_ctx: MiasmContext, ir_assignment1: MiasmIRAssignment,
               ir_assignment2: MiasmIRAssignment) -> Optional[instruction]:
    _, SP_REG, PTR_SIZE = get_constants_for_architecture(miasm_ctx.arch)

    rsp_increment_op = m2_expr.ExprOp("+", m2_expr.ExprId(SP_REG, PTR_SIZE), m2_expr.ExprInt(PTR_SIZE // 8, PTR_SIZE))
    is_rsp_incremented = ir_assignment2[1] == rsp_increment_op
    is_value1_on_stack = ir_assignment1[1].is_mem() and \
                         ir_assignment1[1].ptr.is_id() and ir_assignment1[1].ptr.name == SP_REG
    is_dst2_rsp = ir_assignment2[0].is_id() and \
                  ir_assignment2[0].name == SP_REG

    if is_value1_on_stack and is_rsp_incremented and is_dst2_rsp:
        original_instr_str = f"POP {ir_to_asm_str(ir_assignment1[0])}"
        original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                        miasm_ctx.mdis.attrib)
        logger.debug(original_instr)
        return original_instr

    return None


# Note(ergrelet): `SUB RSP, X` is a special case where there might be some residual
# constraints that the symbolic execution cannot discard, because allocated stack
# slots are live and values might have been assigned to some of them by the
# inserted junk code.
# We thus have to differentiate legit PUSH-like instructions from junked
# `SUB RSP, X` instructions.
def handle_sub_rsp(miasm_ctx: MiasmContext, assign_blk: dict[m2_expr.Expr, m2_expr.Expr]) -> Optional[instruction]:
    _, SP_REG, _ = get_constants_for_architecture(miasm_ctx.arch)

    def is_sub_rsp_expr(expr: m2_expr.Expr) -> bool:
        """
        This matches OP expressions of the form "RSP - X"
        """
        if not expr.is_op():
            return False

        is_binary_add = expr.op == "+" and len(expr.args) == 2
        if not is_binary_add:
            return False

        # One of the operands must be RSP
        rsp_in_expr = any(map(lambda arg: arg.is_id() and arg.name == SP_REG, expr.args))
        # The other operand must be a negative integer
        neg_int_in_expr = any(map(lambda arg: arg.is_int() and expr_int_to_int(arg) < 0, expr.args))

        return rsp_in_expr and neg_int_in_expr

    def is_sub_rsp_blk(ir_assignment: MiasmIRAssignment) -> bool:
        """
        This matches assignments of the form "RSP - X"
        """
        dst, src = ir_assignment
        if not dst.is_id() or not src.is_op():
            return False

        # Destination must be RSP
        dst_is_rsp = dst.name == SP_REG
        return dst_is_rsp and is_sub_rsp_expr(src)

    # Check if a SUB operation is applied to RSP
    sub_rsp_blk = next(filter(is_sub_rsp_blk, assign_blk.items()), None)
    if sub_rsp_blk is not None:
        # Extract allocated size
        allocated_window = (0, expr_int_to_int(sub_rsp_blk[1].args[1]))
        # A `SUB RSP, X` can only replace the block if the ONLY other effects
        # are stack-stored values that fill the freshly allocated window (a
        # PUSH-like instruction).  Any other modified register or arbitrary
        # memory write means the block does more than adjust the stack, so
        # dropping it would change semantics.
        used_window = [0, 0]
        for dst in assign_blk.keys():
            if dst == sub_rsp_blk[0]:
                continue
            if dst.is_mem() and is_sub_rsp_expr(dst.ptr):
                dst_offset_in_stack = expr_int_to_int(dst.ptr.args[1])
                dst_size_in_bytes = dst.size // 8
                used_window[0] = max(used_window[0], dst_offset_in_stack + dst_size_in_bytes)
                used_window[1] = min(used_window[1], dst_offset_in_stack)
            else:
                # Extra register/memory effect: not a pure stack allocation.
                return None
        if tuple(used_window) == allocated_window:
            # All allocated slots are used, must be a PUSH-like instruction
            return None

        original_instr_str = f"SUB {SP_REG}, {-allocated_window[1]}"
        original_instr = miasm_ctx.mdis.arch.fromstring(original_instr_str, miasm_ctx.mdis.loc_db,
                                                        miasm_ctx.mdis.attrib)
        logger.debug(original_instr)
        return original_instr

    return None


def ir_to_asm_str(expr: m2_expr.Expr) -> str:
    match type(expr):
        case m2_expr.ExprMem:
            return mem_ir_to_asm_str(expr)
        case m2_expr.ExprSlice:
            return slice_ir_to_asm_str(expr)
        case _:
            return str(expr)


def mem_ir_to_asm_str(mem_expr: m2_expr.ExprMem) -> str:
    match mem_expr.size:
        case 128 | 64 | 32 | 16 | 8:
            mem_prefix = x86_arch.SIZE2MEMPREFIX[mem_expr.size]
            return f"{mem_prefix} PTR [{mem_expr.ptr}]"
        case _:
            raise ValueError("Invalid ExprMem size")


def slice_ir_to_asm_str(slice_expr: m2_expr.ExprSlice) -> str:
    match type(slice_expr.arg):
        case m2_expr.ExprId:
            # Slice of a register
            return str(AMD64_SLICES_MAPPING[slice_expr])
        case _:
            return str(slice_expr)


def normalize_ir_assigment(miasm_ctx: MiasmContext, ir_assignment: MiasmIRAssignment) -> MiasmIRAssignment:
    """
    Normalize IR assignments by transforming `ExprCompose`s in SRC into
    `ExprSlice`s in DST when appropriate.
    This allows us to properly detect assigments made to subregisters
    (e.g., `EAX`, `AX`, `AL`, `AH`).
    """
    _, _, PTR_SIZE = get_constants_for_architecture(miasm_ctx.arch)
    dst, src = ir_assignment

    # Match ExprId(X) = ExprCompose(Y)
    if dst.is_id() and src.is_compose():
        match len(src.args):
        # 2-way compose (e.g., `EAX`, `AX`, `AL`)
            case 2:
                compose_lower_part, compose_upper_part = src.args
                # If upper bits from DST are kept, it means we're dealing with
                # a 16-bit or 8-bit subregister
                if compose_upper_part.arg == dst and \
                        compose_upper_part.start == compose_lower_part.size and \
                        compose_upper_part.stop == dst.size:
                    # DST -> DST[0:X]
                    new_dst = m2_expr.ExprSlice(dst, 0, compose_lower_part.size)
                    # Concat(SRC[0:X], DST[X:]) -> SRC[0:X]
                    new_src = compose_lower_part
                    return (new_dst, new_src)

                # If upper bits are zeroed out, it means mean we're dealing with
                # a 32-bit subregister
                upper_zero_bits = m2_expr.ExprInt(0, PTR_SIZE // 2)
                if compose_upper_part == upper_zero_bits:
                    # DST -> DST[0:32]
                    new_dst = m2_expr.ExprSlice(dst, 0, compose_lower_part.size)
                    # Concat(SRC, DST[X:]) -> SRC
                    new_src = compose_lower_part

                    return (new_dst, new_src)

            # 3-way compose (e.g., `AH`, `BH`)
            case 3:
                compose_lower_part, compose_mid_part, compose_upper_part = src.args
                # If lower and upper bits from DST are kept, it means we're
                # dealing with a subregister
                if compose_lower_part.arg == dst and \
                        compose_lower_part.start == 0 and \
                        compose_upper_part.arg == dst and \
                        compose_upper_part.stop == dst.size:
                    # DST -> DST[X:Y]
                    new_dst = m2_expr.ExprSlice(dst, compose_lower_part.size,
                                                compose_lower_part.size + compose_mid_part.size)
                    # Concat(DST[0:X], SRC, DST[Y:]) -> SRC
                    new_src = compose_mid_part
                    return (new_dst, new_src)

    return ir_assignment


def is_a_slice_of(slice_expr: m2_expr.Expr, expr: m2_expr.Expr) -> bool:
    return slice_expr.is_slice() and slice_expr.arg == expr  # type:ignore


# Fix RIP relative instructions to make them relocatable
def fix_rip_relative_instruction(miasm_ctx: MiasmContext, asmcfg: AsmCFG, instr: instruction) -> instruction:
    IP_REG, _, PTR_SIZE = get_constants_for_architecture(miasm_ctx.arch)

    rip = m2_expr.ExprId(IP_REG, PTR_SIZE)
    # Note(ergrelet): see https://github.com/cea-sec/miasm/issues/1258#issuecomment-645640366
    # for more information on what the '_' symbol is used for.
    new_next_addr_card = m2_expr.ExprLoc(asmcfg.loc_db.get_or_create_name_location('_'), PTR_SIZE)
    for i, arg in enumerate(instr.args):
        if rip in arg:
            assert instr.offset is not None and instr.l is not None
            next_instr_addr = m2_expr.ExprInt(instr.offset + instr.l, PTR_SIZE)
            fix_dict = {rip: rip + next_instr_addr - new_next_addr_card}
            instr.args[i] = arg.replace_expr(fix_dict)

    # Note(ergrelet): reset the instruction's additional info to avoid
    # certain assembling issues where instruction prefixes are mixed
    # in an illegal way.
    reset_additional_instruction_info(instr)

    return instr


def reset_additional_instruction_info(instr: instruction) -> None:
    instr.additional_info = x86_arch.additional_info()
    instr.additional_info.g1.value = 0
    instr.additional_info.g2.value = 0


def get_constants_for_architecture(architecture: str) -> tuple[str, str, int]:
    match architecture:
        case "x86_32":
            return X86_IP_REG, X86_SP_REG, X86_PTR_SIZE
        case "x86_64":
            return AMD64_IP_REG, AMD64_SP_REG, AMD64_PTR_SIZE
        case _:
            raise NotImplementedError("Unsupported architecture")
