using System.Collections.Immutable;
using System.Reflection;
using System.Reflection.Emit;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text.Json;

namespace OfflineIL;

internal sealed class Names(MetadataReader reader) : ISignatureTypeProvider<string, object?>
{
    public string Definition(TypeDefinitionHandle handle)
    {
        var type = reader.GetTypeDefinition(handle);
        var parent = type.GetDeclaringType();
        return parent.IsNil
            ? Join(reader.GetString(type.Namespace), reader.GetString(type.Name))
            : Definition(parent) + "+" + reader.GetString(type.Name);
    }

    public string Reference(TypeReferenceHandle handle)
    {
        var type = reader.GetTypeReference(handle);
        return type.ResolutionScope.Kind == HandleKind.TypeReference
            ? Reference((TypeReferenceHandle)type.ResolutionScope) + "+" + reader.GetString(type.Name)
            : Join(reader.GetString(type.Namespace), reader.GetString(type.Name));
    }

    public string Type(EntityHandle handle) => handle.Kind switch {
        HandleKind.TypeDefinition => Definition((TypeDefinitionHandle)handle),
        HandleKind.TypeReference => Reference((TypeReferenceHandle)handle),
        HandleKind.TypeSpecification => reader.GetTypeSpecification((TypeSpecificationHandle)handle)
            .DecodeSignature(this, null),
        _ => throw new BadImageFormatException("Unsupported type handle: " + handle.Kind),
    };

    public string Method(MethodDefinitionHandle handle)
    {
        var method = reader.GetMethodDefinition(handle);
        return Format(method.DecodeSignature(this, null), Definition(method.GetDeclaringType()),
            reader.GetString(method.Name));
    }

    public string Field(FieldDefinitionHandle handle)
    {
        var field = reader.GetFieldDefinition(handle);
        return field.DecodeSignature(this, null) + " " + Definition(field.GetDeclaringType())
            + "::" + reader.GetString(field.Name);
    }

    public string Member(MemberReferenceHandle handle)
    {
        var member = reader.GetMemberReference(handle);
        var owner = member.Parent.Kind == HandleKind.MethodDefinition
            ? Method((MethodDefinitionHandle)member.Parent)
            : member.Parent.Kind == HandleKind.ModuleReference ? "<module>" : Type(member.Parent);
        return member.GetKind() == MemberReferenceKind.Method
            ? Format(member.DecodeMethodSignature(this, null), owner, reader.GetString(member.Name))
            : member.DecodeFieldSignature(this, null) + " " + owner + "::" + reader.GetString(member.Name);
    }

    public string Entity(EntityHandle handle) => handle.Kind switch {
        HandleKind.MethodDefinition => Method((MethodDefinitionHandle)handle),
        HandleKind.FieldDefinition => Field((FieldDefinitionHandle)handle),
        HandleKind.MemberReference => Member((MemberReferenceHandle)handle),
        HandleKind.MethodSpecification => MethodSpec((MethodSpecificationHandle)handle),
        HandleKind.TypeDefinition or HandleKind.TypeReference or HandleKind.TypeSpecification => Type(handle),
        HandleKind.StandaloneSignature => "<standalone-signature>",
        _ => throw new BadImageFormatException("Unsupported IL entity: " + handle.Kind),
    };

    private string MethodSpec(MethodSpecificationHandle handle)
    {
        var method = reader.GetMethodSpecification(handle);
        return Entity(method.Method) + " <" + string.Join(", ", method.DecodeSignature(this, null)) + ">";
    }

    private static string Format(MethodSignature<string> signature, string owner, string name)
        => signature.ReturnType + " " + owner + "::" + name
            + (signature.GenericParameterCount > 0 ? "``" + signature.GenericParameterCount : "")
            + "(" + string.Join(", ", signature.ParameterTypes) + ")";

    private static string Join(string space, string name) => space.Length == 0 ? name : space + "." + name;
    public string GetArrayType(string elementType, ArrayShape shape)
        => elementType + "[" + new string(',', shape.Rank - 1) + "]";
    public string GetByReferenceType(string elementType) => elementType + "&";
    public string GetFunctionPointerType(MethodSignature<string> signature)
        => "methodptr(" + signature.ReturnType + "; " + string.Join(", ", signature.ParameterTypes) + ")";
    public string GetGenericInstantiation(string genericType, ImmutableArray<string> typeArguments)
        => genericType + "<" + string.Join(", ", typeArguments) + ">";
    public string GetGenericMethodParameter(object? context, int index) => "!!" + index;
    public string GetGenericTypeParameter(object? context, int index) => "!" + index;
    public string GetModifiedType(string modifier, string type, bool required)
        => type + (required ? " modreq(" : " modopt(") + modifier + ")";
    public string GetPinnedType(string elementType) => elementType + " pinned";
    public string GetPointerType(string elementType) => elementType + "*";
    public string GetPrimitiveType(PrimitiveTypeCode code) => code switch {
        PrimitiveTypeCode.Void => "System.Void", PrimitiveTypeCode.Boolean => "System.Boolean",
        PrimitiveTypeCode.Char => "System.Char", PrimitiveTypeCode.SByte => "System.SByte",
        PrimitiveTypeCode.Byte => "System.Byte", PrimitiveTypeCode.Int16 => "System.Int16",
        PrimitiveTypeCode.UInt16 => "System.UInt16", PrimitiveTypeCode.Int32 => "System.Int32",
        PrimitiveTypeCode.UInt32 => "System.UInt32", PrimitiveTypeCode.Int64 => "System.Int64",
        PrimitiveTypeCode.UInt64 => "System.UInt64", PrimitiveTypeCode.Single => "System.Single",
        PrimitiveTypeCode.Double => "System.Double", PrimitiveTypeCode.String => "System.String",
        PrimitiveTypeCode.IntPtr => "System.IntPtr", PrimitiveTypeCode.UIntPtr => "System.UIntPtr",
        PrimitiveTypeCode.Object => "System.Object", PrimitiveTypeCode.TypedReference => "System.TypedReference",
        _ => throw new BadImageFormatException("Unknown primitive type: " + code),
    };
    public string GetSZArrayType(string elementType) => elementType + "[]";
    public string GetTypeFromDefinition(MetadataReader _, TypeDefinitionHandle handle, byte raw) => Definition(handle);
    public string GetTypeFromReference(MetadataReader _, TypeReferenceHandle handle, byte raw) => Reference(handle);
    public string GetTypeFromSpecification(MetadataReader _, object? context, TypeSpecificationHandle handle, byte raw)
        => reader.GetTypeSpecification(handle).DecodeSignature(this, context);
}

internal static class Program
{
    private static readonly Dictionary<ushort, OpCode> Opcodes = typeof(OpCodes)
        .GetFields(BindingFlags.Public | BindingFlags.Static)
        .Where(field => field.FieldType == typeof(OpCode))
        .Select(field => (OpCode)field.GetValue(null)!)
        .ToDictionary(code => unchecked((ushort)code.Value));

    private static string Token(EntityHandle handle) => "0x" + MetadataTokens.GetToken(handle).ToString("X8");
    private static void Emit(object row) => Console.WriteLine(JsonSerializer.Serialize(row));

    public static int Main(string[] args)
    {
        try {
            if (args.Length < 2 || args[0] is not ("index" or "identity" or "edges" or "constants"))
                throw new ArgumentException("Usage: MetadataIndex index|identity assembly | edges|constants assembly TypeName...");
            using var stream = File.OpenRead(args[1]);
            using var pe = new PEReader(stream);
            if (!pe.HasMetadata) throw new BadImageFormatException("No CLI metadata.");
            var reader = pe.GetMetadataReader();
            var names = new Names(reader);
            if (args[0] is "index" or "identity" or "constants") {
                var assembly = reader.GetAssemblyDefinition();
                var module = reader.GetModuleDefinition();
                stream.Position = 0;
                Emit(new {
                    kind = "assembly", name = reader.GetString(assembly.Name), version = assembly.Version.ToString(),
                    mvid = reader.GetGuid(module.Mvid).ToString(), bytes = stream.Length,
                    sha256 = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant(),
                    type_count = reader.TypeDefinitions.Count, method_count = reader.MethodDefinitions.Count,
                    field_count = reader.FieldDefinitions.Count,
                    references = reader.AssemblyReferences.Select(handle => {
                        var reference = reader.GetAssemblyReference(handle);
                        return new {name = reader.GetString(reference.Name), version = reference.Version.ToString()};
                    }).ToArray(),
                });
                if (args[0] == "index") Index(reader, names);
                else if (args[0] == "constants") Constants(reader, names, args.Skip(2).ToArray());
            } else {
                var selected = args.Skip(2).ToHashSet(StringComparer.Ordinal);
                if (selected.Count == 0) throw new ArgumentException("edges requires exact type names.");
                stream.Position = 0;
                Emit(new {
                    kind = "edge_scope",
                    mvid = reader.GetGuid(reader.GetModuleDefinition().Mvid).ToString(),
                    sha256 = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant(),
                    selected_types = selected.Order().ToArray(),
                });
                var matched = new HashSet<string>();
                int decodedMethods = 0, edgeCount = 0;
                foreach (var handle in reader.TypeDefinitions) {
                    var type = names.Definition(handle);
                    if (!selected.Contains(type)) continue;
                    matched.Add(type);
                    foreach (var method in reader.GetTypeDefinition(handle).GetMethods()) {
                        edgeCount += Edges(pe, reader, names, method);
                        decodedMethods++;
                    }
                }
                if (!selected.SetEquals(matched))
                    throw new ArgumentException("Missing exact types: " + string.Join(", ", selected.Except(matched)));
                Emit(new {kind = "edge_complete", decoded_methods = decodedMethods, edge_count = edgeCount});
            }
            return 0;
        } catch (Exception error) when (error is IOException or BadImageFormatException or
                ArgumentException or InvalidOperationException or OverflowException) {
            Console.Error.WriteLine("metadata-index: " + error.GetType().Name + ": " + error.Message);
            return 2;
        }
    }

    private static void Constants(MetadataReader reader, Names names, string[] requested)
    {
        var selected = requested.ToHashSet(StringComparer.Ordinal);
        if (selected.Count == 0 || selected.Count != requested.Length)
            throw new ArgumentException("constants requires distinct exact enum type names.");
        var found = new HashSet<string>();
        int count = 0;
        Emit(new {kind = "constant_scope", selected_types = selected.Order().ToArray()});
        foreach (var handle in reader.TypeDefinitions) {
            var type = reader.GetTypeDefinition(handle);
            string owner = names.Definition(handle);
            if (!selected.Contains(owner)) continue;
            if (type.BaseType.IsNil || names.Type(type.BaseType) != "System.Enum")
                throw new ArgumentException("Requested type is not an enum: " + owner);
            found.Add(owner);
            int literals = 0;
            foreach (var fieldHandle in type.GetFields()) {
                var field = reader.GetFieldDefinition(fieldHandle);
                if ((field.Attributes & FieldAttributes.Literal) == 0) continue;
                var constantHandle = field.GetDefaultValue();
                if (constantHandle.IsNil) throw new BadImageFormatException("Literal has no Constant row.");
                var constant = reader.GetConstant(constantHandle);
                if (constant.TypeCode != ConstantTypeCode.Int32)
                    throw new ArgumentException("Only exact signed Int32 enum constants are currently supported.");
                byte[] bytes = reader.GetBlobBytes(constant.Value);
                if (bytes.Length != 4) throw new BadImageFormatException("Invalid Int32 Constant size.");
                var blob = reader.GetBlobReader(constant.Value);
                int value = blob.ReadInt32();
                string? description = null;
                foreach (var attributeHandle in field.GetCustomAttributes()) {
                    var attribute = reader.GetCustomAttribute(attributeHandle);
                    if (names.Entity(attribute.Constructor) !=
                        "System.Void System.ComponentModel.DescriptionAttribute::.ctor(System.String)") continue;
                    if (description != null) throw new BadImageFormatException("Ambiguous Description attributes.");
                    var payload = reader.GetBlobReader(attribute.Value);
                    if (payload.ReadUInt16() != 1) throw new BadImageFormatException("Invalid attribute prolog.");
                    description = payload.ReadSerializedString();
                    if (payload.ReadUInt16() != 0 || payload.RemainingBytes != 0)
                        throw new BadImageFormatException("Unsupported Description attribute payload.");
                }
                Emit(new {kind = "enum_constant", token = Token(fieldHandle), owner,
                    name = reader.GetString(field.Name), signature = names.Field(fieldHandle),
                    constant_type = "System.Int32", raw_le_hex = Convert.ToHexString(bytes).ToLowerInvariant(),
                    value, native_description = description});
                literals++;
                count++;
            }
            if (literals == 0) throw new ArgumentException("Requested enum has no literals: " + owner);
            Emit(new {kind = "enum_complete", owner, literal_count = literals});
        }
        if (!selected.SetEquals(found))
            throw new ArgumentException("Missing exact enum types: " + string.Join(", ", selected.Except(found)));
        Emit(new {kind = "constants_complete", type_count = found.Count, constant_count = count});
    }

    private static void Index(MetadataReader reader, Names names)
    {
        foreach (var handle in reader.TypeDefinitions) {
            var type = reader.GetTypeDefinition(handle);
            var owner = names.Definition(handle);
            Emit(new {kind = "type", token = Token(handle), name = owner,
                attributes = type.Attributes.ToString(), base_type = type.BaseType.IsNil ? null : names.Type(type.BaseType)});
            foreach (var fieldHandle in type.GetFields()) {
                var field = reader.GetFieldDefinition(fieldHandle);
                Emit(new {kind = "field", token = Token(fieldHandle), owner,
                    name = reader.GetString(field.Name), signature = names.Field(fieldHandle),
                    attributes = field.Attributes.ToString()});
            }
            foreach (var methodHandle in type.GetMethods()) {
                var method = reader.GetMethodDefinition(methodHandle);
                Emit(new {kind = "method", token = Token(methodHandle), owner,
                    name = reader.GetString(method.Name), signature = names.Method(methodHandle),
                    attributes = method.Attributes.ToString(), rva = method.RelativeVirtualAddress,
                    generic_arity = method.GetGenericParameters().Count});
            }
        }
    }

    private static int Edges(PEReader pe, MetadataReader reader, Names names, MethodDefinitionHandle handle)
    {
        var method = reader.GetMethodDefinition(handle);
        if (method.RelativeVirtualAddress == 0) return 0;
        int edgeCount = 0;
        var body = pe.GetMethodBody(method.RelativeVirtualAddress);
        var il = body.GetILReader();
        while (il.RemainingBytes > 0) {
            var offset = il.Offset;
            ushort value = il.ReadByte();
            if (value == 0xfe) value = (ushort)(0xfe00 | il.ReadByte());
            if (!Opcodes.TryGetValue(value, out var op))
                throw new BadImageFormatException($"Unknown opcode {value:X4} in {Token(handle)}.");
            int operand;
            switch (op.OperandType) {
                case OperandType.InlineNone: continue;
                case OperandType.InlineField:
                case OperandType.InlineMethod:
                case OperandType.InlineType:
                case OperandType.InlineTok:
                case OperandType.InlineSig:
                    operand = il.ReadInt32();
                    var target = MetadataTokens.EntityHandle(operand);
                    Emit(new {kind = "edge", source_token = Token(handle),
                        source_signature = names.Method(handle), il_offset = "IL_" + offset.ToString("X4"),
                        opcode = op.Name, target_token = Token(target), target_kind = target.Kind.ToString(),
                        target_signature = names.Entity(target)});
                    edgeCount++;
                    continue;
                case OperandType.InlineSwitch:
                    var count = il.ReadInt32();
                    if (count < 0 || count > il.RemainingBytes / 4) throw new BadImageFormatException("Invalid switch.");
                    il.Offset += count * 4;
                    continue;
                default:
                    operand = op.OperandType switch {
                        OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                        OperandType.InlineVar => 2,
                        OperandType.InlineBrTarget or OperandType.InlineI or OperandType.ShortInlineR or OperandType.InlineString => 4,
                        OperandType.InlineI8 or OperandType.InlineR => 8,
                        _ => throw new BadImageFormatException("Unsupported operand kind: " + op.OperandType),
                    };
                    if (operand > il.RemainingBytes) throw new BadImageFormatException("Truncated IL.");
                    il.Offset += operand;
                    continue;
            }
        }
        return edgeCount;
    }
}
