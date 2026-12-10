"""Pure PE/CLI metadata header reader extracting Module.Mvid without loading code."""

import struct
import uuid


def pe_mvid(data: bytes) -> str:
    """Decode only PE/CLI metadata stream headers and Module.Mvid, never code."""
    def unpack(fmt: str, offset: int):
        size = struct.calcsize(fmt)
        if offset < 0 or offset + size > len(data):
            raise ValueError("Truncated PE/CLI header.")
        values = struct.unpack_from(fmt, data, offset)
        return values[0] if len(values) == 1 else values

    if data[:2] != b"MZ":
        raise ValueError("Not a PE file.")
    pe = unpack("<I", 60)
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("PE signature absent.")
    sections = unpack("<H", pe + 6)
    optional_size = unpack("<H", pe + 20)
    optional = pe + 24
    magic = unpack("<H", optional)
    directory = optional + ({0x10B: 96, 0x20B: 112}.get(magic, -10000))
    section_start = optional + optional_size

    def offset(rva: int) -> int:
        for index in range(sections):
            start = section_start + index * 40
            virtual_size, virtual_address, raw_size, raw_start = unpack("<IIII", start + 8)
            if virtual_address <= rva < virtual_address + max(virtual_size, raw_size):
                result = raw_start + rva - virtual_address
                if result >= raw_start + raw_size:
                    raise ValueError("RVA has no file bytes.")
                return result
        raise ValueError("RVA is outside file-backed sections.")

    cli = offset(unpack("<I", directory + 14 * 8))
    metadata = offset(unpack("<I", cli + 8))
    if unpack("<I", metadata) != 0x424A5342:
        raise ValueError("CLI metadata signature absent.")
    version_size = unpack("<I", metadata + 12)
    position = (metadata + 16 + version_size + 3) & ~3
    streams = unpack("<H", position + 2)
    position += 4
    locations = {}
    if not 1 <= streams <= 16:
        raise ValueError("Unexpected CLI stream count.")
    for _ in range(streams):
        relative, length = unpack("<II", position)
        name_start = position + 8
        end = data.find(b"\0", name_start, name_start + 32)
        if end < 0:
            raise ValueError("Unterminated metadata stream name.")
        name = data[name_start:end].decode("ascii")
        if metadata + relative + length > len(data):
            raise ValueError("Truncated metadata stream.")
        locations[name] = (metadata + relative, length)
        position = (end + 4) & ~3
    table, _ = locations.get("#~", locations.get("#-", (-1, 0)))
    guid, guid_size = locations.get("#GUID", (-1, 0))
    if table < 0 or guid < 0:
        raise ValueError("Module tables/GUID heap absent.")
    heap_sizes = unpack("<B", table + 6)
    valid = unpack("<Q", table + 8)
    if not valid & 1:
        raise ValueError("Module table absent.")
    rows = bin(valid).count("1")
    row = table + 24 + rows * 4
    string_index = 4 if heap_sizes & 1 else 2
    guid_index = 4 if heap_sizes & 2 else 2
    mvid_index = unpack("<I" if guid_index == 4 else "<H", row + 2 + string_index)
    if mvid_index < 1 or mvid_index * 16 > guid_size:
        raise ValueError("Module.Mvid index out of bounds.")
    start = guid + (mvid_index - 1) * 16
    return str(uuid.UUID(bytes_le=data[start:start + 16]))
