from typing import Optional

import lief
import miasm.expression.expression as m2_expr
from miasm.core.asmblock import AsmBlock, AsmCFG, asm_resolve_final, bbl_simplifier
from miasm.core.interval import interval

from themida_unmutate.miasm_utils import (MiasmContext, MiasmFunctionInterval, generate_code_redirect_patch,
                                          asm_resolve_final_in_place)

NEW_SECTION_NAME = ".unmut"
NEW_SECTION_MAX_SIZE = 2**16


def rebuild_simplified_binary(
    miasm_ctx: MiasmContext,
    func_addr_to_simplified_cfg: dict[int, tuple[int, AsmCFG, MiasmFunctionInterval]],
    input_binary_path: str,
    output_binary_path: str,
    reassemble_in_place: bool,
) -> None:
    """
    Reassemble functions' `AsmCFG` and rewrite the input binary with simplified
    machine code.
    """
    if len(func_addr_to_simplified_cfg) == 0:
        raise ValueError("`protected_function_addrs` cannot be empty")

    if reassemble_in_place:
        __rebuild_simplified_binary_in_place(miasm_ctx, func_addr_to_simplified_cfg, input_binary_path,
                                             output_binary_path)
    else:
        __rebuild_simplified_binary_in_new_section(miasm_ctx, func_addr_to_simplified_cfg, input_binary_path,
                                                   output_binary_path)


def _clone_asmcfg(asmcfg: AsmCFG) -> AsmCFG:
    """Shallow-clone blocks of an AsmCFG so graph simplification does not
    mutate the caller's CFG."""
    clone = AsmCFG(asmcfg.loc_db)
    for block in asmcfg.blocks:
        new_block = AsmBlock(asmcfg.loc_db, block.loc_key)
        new_block.lines = list(block.lines)
        new_block.bto = set(block.bto)
        clone.add_block(new_block)
    clone.rebuild_edges()
    return clone


def _has_self_target_branch(asmcfg: AsmCFG) -> bool:
    for block in asmcfg.blocks:
        for line in block.lines:
            for arg in getattr(line, "args", []):
                for exprloc in m2_expr.get_expr_locs(arg):
                    if exprloc.loc_key == block.loc_key:
                        return True
    return False


def _simplify_cfg_safely(asmcfg: AsmCFG) -> AsmCFG:
    """Run miasm's bbl_simplifier on a clone, falling back to the original CFG
    if merging would turn a branch/call into a self-reference (which miasm's
    assembler cannot encode after relocation)."""
    try:
        candidate = bbl_simplifier(_clone_asmcfg(asmcfg))
    except Exception:
        return asmcfg
    if _has_self_target_branch(candidate):
        return asmcfg
    return candidate


def _estimate_unmut_section_size(func_addr_to_simplified_cfg) -> int:
    """Conservative upper bound for the reassembled code size."""
    total = 16 * len(func_addr_to_simplified_cfg)
    for _, (_, simplified_asmcfg, _) in func_addr_to_simplified_cfg.items():
        for block in simplified_asmcfg.blocks:
            total += 16
            total += 16 * len(block.lines)
    return total


def __rebuild_simplified_binary_in_new_section(
    miasm_ctx: MiasmContext,
    func_addr_to_simplified_cfg: dict[int, tuple[int, AsmCFG, MiasmFunctionInterval]],
    input_binary_path: str,
    output_binary_path: str,
) -> None:
    """
    Reassemble functions' `AsmCFG` and rewrite the input binary with simplified
    machine code in a new code section.
    """
    func_heads = {
        addr: miasm_ctx.loc_db.get_offset_location(val[0])
        for addr, val in func_addr_to_simplified_cfg.items()
    }
    section_size = max(NEW_SECTION_MAX_SIZE, _estimate_unmut_section_size(func_addr_to_simplified_cfg))
    last_error: Optional[RuntimeError] = None
    for _ in range(6):
        try:
            __try_rebuild_in_new_section(
                miasm_ctx, func_addr_to_simplified_cfg, func_heads, input_binary_path,
                output_binary_path, section_size,
            )
            return
        except RuntimeError as exc:
            if "enough space" not in str(exc):
                raise
            last_error = exc
            section_size *= 2
    assert last_error is not None
    raise last_error


def __try_rebuild_in_new_section(
    miasm_ctx: MiasmContext,
    func_addr_to_simplified_cfg: dict[int, tuple[int, AsmCFG, MiasmFunctionInterval]],
    func_heads: dict[int, object],
    input_binary_path: str,
    output_binary_path: str,
    section_size: int,
) -> None:
    # Open the target binary with LIEF
    pe_obj = lief.PE.parse(input_binary_path)
    if pe_obj is None:
        raise Exception(f"Failed to parse PE '{input_binary_path}'")

    # Create a new code section
    unmut_section = lief.PE.Section([0] * section_size, NEW_SECTION_NAME,
                                    lief.PE.Section.CHARACTERISTICS.CNT_CODE.value
                                    | lief.PE.Section.CHARACTERISTICS.MEM_READ.value
                                    | lief.PE.Section.CHARACTERISTICS.MEM_EXECUTE.value)
    pe_obj.add_section(unmut_section)
    unmut_section = pe_obj.get_section(NEW_SECTION_NAME)
    unmut_section_base = pe_obj.imagebase + unmut_section.virtual_address
    unmut_section_end = unmut_section_base + unmut_section.virtual_size

    # Reassemble simplified AsmCFGs
    original_to_simplified: dict[int, int] = {}
    next_min_offset_for_asm = 0
    unmut_section_patches: list[tuple[int, bytes]] = []
    for protected_func_addr, val in \
            func_addr_to_simplified_cfg.items():
        original_code_addr, simplified_asmcfg, _ = val
        # Simplify CFG further (by merging basic blocks when possible)
        simplified_asmcfg = _simplify_cfg_safely(simplified_asmcfg)

        # Unpin blocks to be able to relocate the whole CFG
        head = func_heads[protected_func_addr]
        for ir_block in simplified_asmcfg.blocks:
            if miasm_ctx.loc_db.get_location_offset(ir_block.loc_key) is not None:
                miasm_ctx.loc_db.unset_location_offset(ir_block.loc_key)

        # Relocate the function's entry block
        miasm_ctx.loc_db.set_location_offset(head, unmut_section_base + next_min_offset_for_asm)

        # Generate the simplified machine code
        new_section_patches = asm_resolve_final(
            miasm_ctx.mdis.arch,
            simplified_asmcfg,
            dst_interval=interval([(unmut_section_base + next_min_offset_for_asm,
                                    unmut_section_end)]))

        # Merge patches into the patch list
        for patch in new_section_patches.items():
            unmut_section_patches.append(patch)

        # Associate original addr to simplified addr
        original_to_simplified[protected_func_addr] = min(new_section_patches.keys())
        next_min_offset_for_asm = max(new_section_patches.keys()) - unmut_section_base + 15

    # Overwrite the new section's content
    new_section_size = next_min_offset_for_asm
    new_content = bytearray([0] * new_section_size)
    for addr, data in unmut_section_patches:
        offset = addr - unmut_section_base
        new_content[offset:offset + len(data)] = data
    unmut_section.content = memoryview(new_content)

    # Redirect functions to their simplified versions
    protected_function_addrs = func_addr_to_simplified_cfg.keys()
    unmut_jmp_patches: list[tuple[int, bytes]] = []
    for target_addr in protected_function_addrs:
        # Generate a single-block AsmCFG with a JMP to the simplified version
        simplified_func_addr = original_to_simplified[target_addr]
        unmut_jmp_patch = generate_code_redirect_patch(miasm_ctx, target_addr, simplified_func_addr)
        unmut_jmp_patches.append(unmut_jmp_patch)

    # Find the section containing the original function
    text_section = __section_from_virtual_address(pe_obj, next(iter(protected_function_addrs)))
    assert text_section is not None

    # Apply patches
    text_section_base = pe_obj.imagebase + text_section.virtual_address
    text_section_bytes = bytearray(text_section.content)
    for addr, data in unmut_jmp_patches:
        offset = addr - text_section_base
        text_section_bytes[offset:offset + len(data)] = data
    text_section.content = memoryview(text_section_bytes)

    # Invoke the builder
    builder = lief.PE.Builder(pe_obj)
    builder.build()

    # Save the result
    builder.write(output_binary_path)


def __rebuild_simplified_binary_in_place(
    miasm_ctx: MiasmContext,
    func_addr_to_simplified_cfg: dict[int, tuple[int, AsmCFG, MiasmFunctionInterval]],
    input_binary_path: str,
    output_binary_path: str,
) -> None:
    """
    Reassemble functions' `AsmCFG` and rewrite the input binary with simplified
    machine code by overwriting the mutated code.
    """
    # Open the target binary with LIEF
    pe_obj = lief.PE.parse(input_binary_path)
    if pe_obj is None:
        raise Exception(f"Failed to parse PE '{input_binary_path}'")

    # Reassemble simplified AsmCFGs
    original_to_simplified: dict[int, int] = {}
    unmut_patches: list[tuple[int, bytes]] = []
    for protected_func_addr, val in \
            func_addr_to_simplified_cfg.items():
        original_code_addr, simplified_asmcfg, orignal_asmcfg_interval = val

        # Generate the simplified machine code
        new_section_patches = asm_resolve_final_in_place(miasm_ctx.loc_db,
                                                         miasm_ctx.mdis.arch,
                                                         simplified_asmcfg,
                                                         dst_interval=orignal_asmcfg_interval)

        # Merge patches into the patch list
        for patch in new_section_patches.items():
            unmut_patches.append(patch)

        # Associate original addr to simplified addr
        original_to_simplified[protected_func_addr] = original_code_addr

    # Apply patches to every section they belong to.  A single mutated
    # function can span multiple sections (e.g. `.HB8` and `.text`), so we
    # must not assume that all blocks live in the section of the entry point.
    section_updates: dict[int, tuple[object, int, bytearray]] = {}
    for addr, data in unmut_patches:
        section = __section_from_virtual_address(pe_obj, addr)
        if section is None:
            raise Exception(f"Patch address 0x{addr:x} is outside of any section")
        section_id = section.virtual_address
        if section_id not in section_updates:
            section_updates[section_id] = (section, pe_obj.imagebase + section.virtual_address,
                                           bytearray(section.content))
        _, section_base, new_content = section_updates[section_id]
        offset = addr - section_base
        if offset < 0 or offset + len(data) > len(new_content):
            raise Exception(f"Patch at 0x{addr:x} does not fit in section "
                            f"0x{section.virtual_address:x}")
        new_content[offset:offset + len(data)] = data
    for section, _, new_content in section_updates.values():
        section.content = memoryview(new_content)

    # Redirect functions to their simplified versions.  When the protected
    # code is rewritten in place at the same address (e.g. `--no-trampoline`),
    # no redirect is needed -- and a JMP to itself would clobber the rewritten
    # entry.
    protected_function_addrs = func_addr_to_simplified_cfg.keys()
    unmut_jmp_patches: list[tuple[int, bytes]] = []
    for target_addr in protected_function_addrs:
        # Generate a single-block AsmCFG with a JMP to the simplified version
        simplified_func_addr = original_to_simplified[target_addr]
        if simplified_func_addr == target_addr:
            continue
        unmut_jmp_patch = generate_code_redirect_patch(miasm_ctx, target_addr, simplified_func_addr)
        unmut_jmp_patches.append(unmut_jmp_patch)

    if unmut_jmp_patches:
        # Find the section containing the original function
        text_section = __section_from_virtual_address(pe_obj, next(iter(protected_function_addrs)))
        assert text_section is not None

        # Apply patches
        text_section_base = pe_obj.imagebase + text_section.virtual_address
        text_section_bytes = bytearray(text_section.content)
        for addr, data in unmut_jmp_patches:
            offset = addr - text_section_base
            text_section_bytes[offset:offset + len(data)] = data
        text_section.content = memoryview(text_section_bytes)

    # Invoke the builder
    builder = lief.PE.Builder(pe_obj)
    builder.build()

    # Save the result
    builder.write(output_binary_path)


def __section_from_virtual_address(lief_bin: lief.Binary, virtual_addr: int) -> Optional[lief.Section]:
    rva = virtual_addr - lief_bin.imagebase
    return __section_from_rva(lief_bin, rva)


def __section_from_rva(lief_bin: lief.Binary, rva: int) -> Optional[lief.Section]:
    for s in lief_bin.sections:
        if s.virtual_address <= rva < s.virtual_address + s.size:
            assert isinstance(s, lief.Section)
            return s

    return None
